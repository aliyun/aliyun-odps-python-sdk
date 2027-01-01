#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright 1999-2026 Alibaba Group Holding Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import calendar
import datetime
import functools
import itertools
import os
import textwrap
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

import pytest

from .. import utils

try:
    from ..src.utils_c import CMillisecondsConverter
except ImportError:
    CMillisecondsConverter = None

mytimetuple = namedtuple(
    "TimeTuple",
    [s for s in dir(datetime.datetime.now().timetuple()) if s.startswith("tm_")],
)


def test_replace_sql_parameters():
    cases = [
        {
            "ns": {
                "dss": ["20180101", "20180102", "20180101"],
            },
            "sql": "select * from dual where id in :dss",
            "expected": [
                "select * from dual where id in ('20180101', '20180102', '20180101')"
            ],
        },
        {
            "ns": {
                "dss": set(["20180101", "20180102", "20180101"]),
            },
            "sql": "select * from dual where id in :dss",
            "expected": [
                "select * from dual where id in ('20180101', '20180102')",
                "select * from dual where id in ('20180102', '20180101')",
            ],
        },
        {
            "ns": {"test1": "new_test1", "test3": "new_'test3'"},
            "sql": "select :test1 from dual where :test2 > 0 and f=:test3.abc",
            "expected": [
                r"select 'new_test1' from dual where :test2 > 0 and f='new_\'test3\''.abc"
            ],
        },
        {
            "ns": {
                "dss": ("20180101", "20180102", 20180101),
            },
            "sql": "select * from dual where id in :dss",
            "expected": [
                "select * from dual where id in ('20180101', '20180102', 20180101)"
            ],
        },
        {
            "ns": {
                "ds": "20180101",
                "dss": ("20180101", 20180101),
                "id": 21312,
                "price": 6.4,
                "prices": (123, "123", 6.4),
            },
            "sql": "select * from dual where ds = :ds or ds in :dss and id = :id "
            "and price > :price or price in :prices",
            "expected": [
                "select * from dual where ds = '20180101' or ds in ('20180101', 20180101) "
                "and id = 21312 and price > {0!r} or price in (123, '123', {0!r})".format(
                    6.4
                )
            ],
        },
    ]
    for case in cases:
        assert utils.replace_sql_parameters(case["sql"], case["ns"]) in case["expected"]


def test_split_sql():
    cases = [
        {
            "sql": " select * from pyodps_iris",
            "parts": ["select * from pyodps_iris"],
        },
        {
            "sql": " select * from pyodps_iris; -- no means",
            "parts": ["select * from pyodps_iris;"],
        },
        {
            "sql": """
            @val1 = select *
            from pyodps_iris; ; -- first stmt;
            select *, ';' as semicolon from @val1;
            """,
            "parts": [
                """
                @val1 = select *
                from pyodps_iris;
                """,
                "select *, ';' as semicolon from @val1;",
            ],
        },
        {
            "sql": r"""
            @val1 = (select category as `category;`, /* omitting
            stuff; */
            from pyodps_iris) union
            (select category2 as `category;` from pyodps_iris2);
            select *, '\';' as semicolon from @val1;
            /* blank line */ ;
            """,
            "parts": [
                """
                @val1 = (select category as `category;`, /* omitting
                stuff; */
                from pyodps_iris) union
                (select category2 as `category;` from pyodps_iris2);
                """,
                r"select *, '\';' as semicolon from @val1;",
            ],
        },
        {
            "sql": r"""
                    -- This is a comment before all statements
                    @var1 = SELECT /*+ HINT_A */ col1
                    FROM table1
                    WHERE id = 1; -- comment for statement 1
                    /*
                      Multi-line comment
                      between statements
                    */
                    SELECT col2, -- inline comment for col2
                           col3 /* block comment for col3 */
                    FROM table2;
                    -- Another comment
                    """,
            "parts": [
                """
                @var1 = SELECT /*+ HINT_A */ col1
                FROM table1
                WHERE id = 1;
                """,
                """
                SELECT col2, -- inline comment for col2
                       col3 /* block comment for col3 */
                FROM table2;
                """,
            ],
        },
        {
            "sql": ";",
            "parts": [],
        },
    ]
    for case in cases:
        sql = textwrap.dedent(case["sql"])
        parts = [textwrap.dedent(p).strip() for p in case["parts"]]
        assert utils.split_sql_by_semicolon(sql) == parts


def test_experimental():
    @utils.experimental("Experimental method")
    def fun():
        pass

    try:
        os.environ["PYODPS_EXPERIMENTAL"] = "false"
        pytest.raises(utils.ExperimentalNotAllowed, fun)
    finally:
        del os.environ["PYODPS_EXPERIMENTAL"]


@pytest.mark.parametrize(
    "force_py", (False, True) if CMillisecondsConverter else (True,)
)
def test_time_convert_native(force_py):
    class GMT8(datetime.tzinfo):
        def utcoffset(self, dt):
            return datetime.timedelta(hours=8)

        def dst(self, date_time):
            return datetime.timedelta(0)

        def tzname(self, dt):
            return "GMT +8"

    class UTC(datetime.tzinfo):
        def utcoffset(self, dt):
            return datetime.timedelta(hours=0)

        def dst(self, date_time):
            return datetime.timedelta(0)

        def tzname(self, dt):
            return "UTC"

    to_milliseconds = functools.partial(utils.to_milliseconds, force_py=force_py)
    to_datetime = functools.partial(utils.to_datetime, force_py=force_py)

    base_time = datetime.datetime.now().replace(microsecond=0)
    base_time_utc = datetime.datetime.utcfromtimestamp(
        time.mktime(base_time.timetuple())
    )
    milliseconds = int(time.mktime(base_time.timetuple())) * 1000

    assert milliseconds == to_milliseconds(base_time, local_tz=True)
    assert milliseconds == to_milliseconds(base_time_utc, local_tz=False)

    assert to_datetime(milliseconds, local_tz=True) == base_time
    assert to_datetime(milliseconds, local_tz=False) == base_time_utc

    base_time = datetime.datetime.now(tz=GMT8()).replace(microsecond=0)
    milliseconds = int(calendar.timegm(base_time.astimezone(UTC()).timetuple())) * 1000

    assert milliseconds == to_milliseconds(base_time, local_tz=True)
    assert milliseconds == to_milliseconds(base_time, local_tz=False)
    assert milliseconds == to_milliseconds(base_time, local_tz=UTC())

    assert to_datetime(milliseconds, local_tz=GMT8()) == base_time

    base_time = base_time.replace(tzinfo=None)

    assert milliseconds == to_milliseconds(base_time, local_tz=GMT8())

    base_time = datetime.datetime(1969, 12, 30, 21, 42, 23, 211000)
    assert base_time == to_datetime(to_milliseconds(base_time))


_zone_funcs = []
try:
    import pytz

    _zone_funcs.append(pytz.timezone)
except ImportError:
    pass
try:
    import zoneinfo

    _zone_funcs.append(zoneinfo.ZoneInfo)
except ImportError:
    pass
_force_py_args = [False, True] if CMillisecondsConverter else [True]


@pytest.mark.parametrize("force_py", _force_py_args)
@pytest.mark.parametrize(
    "value,expected",
    [
        (datetime.datetime(2004, 6, 1, 9, 30, 0, 1000), 1086082200001),
        (datetime.datetime(1969, 12, 31, 23, 59, 59, 999999), -1),
    ],
)
def test_to_milliseconds_precision(force_py, value, expected):
    assert utils.to_milliseconds(value, local_tz=False, force_py=force_py) == expected

    offset = datetime.timezone(datetime.timedelta(hours=8))
    aware = value.replace(tzinfo=datetime.timezone.utc).astimezone(offset)
    assert utils.to_milliseconds(aware, force_py=force_py) == expected


@pytest.mark.parametrize(
    "force_py,zone_func",
    list(itertools.product(_force_py_args, _zone_funcs)),
)
def test_time_convert_with_tz(force_py, zone_func):
    to_milliseconds = functools.partial(utils.to_milliseconds, force_py=force_py)
    to_datetime = functools.partial(utils.to_datetime, force_py=force_py)

    base_time = datetime.datetime.now(tz=zone_func("Etc/GMT-8")).replace(microsecond=0)
    milliseconds = (
        int(calendar.timegm(base_time.astimezone(zone_func("UTC")).timetuple())) * 1000
    )

    assert to_datetime(milliseconds, local_tz="Etc/GMT-8") == base_time

    base_time = base_time.replace(tzinfo=None)

    assert milliseconds == to_milliseconds(base_time, local_tz="Etc/GMT-8")
    assert milliseconds == to_milliseconds(base_time, local_tz=zone_func("Etc/GMT-8"))

    base_time = datetime.datetime.now(tz=zone_func("Etc/GMT-8")).replace(microsecond=0)
    milliseconds = time.mktime(base_time.timetuple()) * 1000

    assert milliseconds == to_milliseconds(base_time, local_tz=True)
    assert milliseconds == to_milliseconds(base_time, local_tz=False)
    assert milliseconds == to_milliseconds(base_time, local_tz="Etc/GMT-1")
    assert milliseconds == to_milliseconds(base_time, local_tz=zone_func("Etc/GMT-1"))


def test_thread_local_attribute():
    class TestClass:
        _no_defaults = utils.thread_local_attribute("test_thread_local")
        _defaults = utils.thread_local_attribute(
            "test_thread_local", lambda: "TestValue"
        )

    inst = TestClass()
    pytest.raises(AttributeError, lambda: inst._no_defaults)
    assert inst._defaults == "TestValue"

    inst._no_defaults = "TestManualValue1"
    assert inst._no_defaults == "TestManualValue1"
    inst._defaults = "TestManualValue2"
    assert inst._defaults == "TestManualValue2"

    executor = ThreadPoolExecutor(1)

    def test_fn():
        pytest.raises(AttributeError, lambda: inst._no_defaults)
        assert inst._defaults == "TestValue"

        inst._no_defaults = "TestManualValue1"
        assert inst._no_defaults == "TestManualValue1"
        inst._defaults = "TestManualValue2"
        assert inst._defaults == "TestManualValue2"

    executor.submit(test_fn).result()


def test_wait_function_compatibility():
    @utils.with_wait_argument
    def arg_holder(arg, async_=False, kwa=False):
        return async_

    @utils.with_wait_argument
    def arg_holder_kw(arg, async_=False, kwa=False, **kw):
        return async_

    with pytest.warns(DeprecationWarning):
        assert arg_holder(0, True)

    with pytest.warns(Warning) as warn_info:
        assert arg_holder(0, async_=True, kwa=True, no_exist_arg=True)
    assert len(warn_info) == 1
    assert "no_exist_arg" in str(warn_info[0].message)
    assert "kwa" not in str(warn_info[0].message)

    with pytest.warns(None) as warn_info:
        assert arg_holder_kw(0, async_=True, kwa=True, no_exist_arg=True)
    assert len(warn_info) == 0

    assert arg_holder(0, **{"async": True})
    assert arg_holder(0, async_=True)
    assert arg_holder(0, wait=False)


def test_split_backquoted():
    with pytest.raises(ValueError):
        utils.split_backquoted("ab.c.de", "`")

    res = utils.split_backquoted("ab", ".")
    assert res == ["ab"]

    res = utils.split_backquoted("ab cd")
    assert res == ["ab", "cd"]

    res = utils.split_backquoted("`ab.c.de`", ".")
    assert res == ["`ab.c.de`"]

    res = utils.split_backquoted("ab.c.de", ".")
    assert res == ["ab", "c", "de"]

    res = utils.split_backquoted("`a``b`.c.`d``e`", ".")
    assert res == ["`a``b`", "c", "`d``e`"]

    res = utils.split_backquoted("`a``b`.c.`d``e`", ".", 1)
    assert res == ["`a``b`", "c.`d``e`"]


def test_call_with_retry():
    retry_idx = 0
    ret_exc = None

    def func(delay=0):
        nonlocal retry_idx
        if delay:
            time.sleep(delay)
        if retry_idx < 3:
            retry_idx += 1
            raise ValueError

    # test cases for retry times
    with pytest.raises(ValueError):
        retry_idx = 0
        utils.call_with_retry(func, retry_times=1, exc_type=(TypeError, ValueError))
    assert retry_idx == 2

    retry_idx = 0
    utils.call_with_retry(func, retry_times=3, exc_type=(TypeError, ValueError))
    assert retry_idx == 3

    retry_idx = 0
    utils.call_with_retry(
        func, retry_times=3, exc_type=lambda ex: isinstance(ex, ValueError)
    )
    assert retry_idx == 3

    retry_idx = 0
    with pytest.raises(ValueError):
        utils.call_with_retry(
            func, retry_times=3, exc_type=lambda ex: isinstance(ex, IndexError)
        )
    assert retry_idx == 1

    retry_idx = 0
    exc_info = utils.call_with_retry(
        func, retry_times=1, exc_type=(TypeError, ValueError), no_raise=True
    )
    assert isinstance(exc_info[1], ValueError)
    assert retry_idx == 2

    delay_func = functools.partial(func, delay=0.5)
    with pytest.raises(ValueError):
        retry_idx = 0
        utils.call_with_retry(delay_func, retry_times=None, retry_timeout=0.7)
    assert retry_idx == 2

    retry_idx = 0
    utils.call_with_retry(delay_func, retry_times=None, retry_timeout=2.2)
    assert retry_idx == 3

    retry_idx = 0
    exc_info = utils.call_with_retry(
        delay_func, retry_times=None, retry_timeout=0.7, no_raise=True
    )
    assert isinstance(exc_info[1], ValueError)
    assert retry_idx == 2

    def on_exception_func(ex, ret_val=True):
        nonlocal ret_exc
        ret_exc = ex
        return ret_val

    with pytest.raises(ValueError):
        retry_idx = 0
        utils.call_with_retry(
            delay_func,
            retry_times=None,
            retry_timeout=0.7,
            on_exception_func=on_exception_func,
        )
    assert isinstance(ret_exc, ValueError)
    assert retry_idx == 2

    retry_idx = 0
    utils.call_with_retry(
        delay_func,
        retry_times=None,
        retry_timeout=0.7,
        on_exception_func=functools.partial(on_exception_func, ret_val=False),
    )
    assert isinstance(ret_exc, ValueError)
    assert retry_idx == 3
