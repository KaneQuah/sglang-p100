"""A watchdog whose debug dump waits on the stuck device must still act on the timeout."""

import threading
import unittest
from unittest import mock

from sglang.srt.utils import watchdog
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestWatchdogStuckDump(CustomTestCase):
    def test_a_dump_that_never_returns_does_not_stop_the_crash(self):
        crashing, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        with (
            mock.patch.object(watchdog.WatchdogRaw, "DUMP_INFO_LIMIT_S", 0.2, create=True),
            mock.patch.object(watchdog, "pyspy_dump_schedulers"),
            mock.patch.object(watchdog, "psutil"),  # no signal to the real parent
        ):
            watchdog.WatchdogRaw(
                debug_name="test",
                get_counter=lambda: 1,
                is_active=lambda: True,
                watchdog_timeout=0.2,
                dump_info=release.wait,
                before_crash=crashing.set,
            )
            self.assertTrue(crashing.wait(10))


if __name__ == "__main__":
    unittest.main()
