import unittest
import tempfile
from unittest.mock import Mock, patch

from core.client import BiliRewardClient
from core.constants import NAV_URL
from core.errors import (BiliAwardInfoIncompleteError, BiliCookieInvalidError,
                         BiliRateLimitError, BiliRequestError, BiliRewardError,
                         BiliRewardCancelledError, BiliRewardTimeoutError,
                         BiliRetryableResponseError)
from core.models import AwardInfo, ClaimExecutionControl, ClaimOptions, PreparedLinkTask, RunSettings
from core.network import RequestLimiter
from core.service import RewardService
from ui.worker import LoginWorker

AWARD = AwardInfo("activity", "activity", "task", "reward")
SUCCESS = {"code": 0, "data": {"extra_info": {"cdkey_content": "TEST-KEY"}}}


def response(payload, status=200):
    result = Mock(status_code=status)
    result.json.return_value = payload
    result.__enter__ = Mock(return_value=result)
    result.__exit__ = Mock(return_value=False)
    return result


class FrequencyRetryTests(unittest.TestCase):
    def client(self, ignore=False):
        client = BiliRewardClient("bili_jct=fake", limiter=RequestLimiter(0),
                                  ignore_risk_control=ignore)
        self.addCleanup(client.close)
        client.get_web_sign = Mock(return_value="test=1")
        client._session = Mock(return_value=Mock())
        return client

    def test_frequency_responses_retry_without_opt_in_in_both_dispatch_modes(self):
        for asynchronous in (False, True):
            for payload in ({"code": -702}, {"code": -705},
                            {"code": 999, "message": "请求频率过高，请稍后再试"}):
                with self.subTest(async_dispatch=asynchronous, payload=payload):
                    client = self.client()
                    logs = []
                    client._session().request.side_effect = [response(payload), response(SUCCESS)]
                    _, key = client.claim_award("task", award_info=AWARD, max_retry=2,
                                                retry_interval=0, async_dispatch=asynchronous,
                                                log_callback=logs.append)
                    self.assertEqual(key, "TEST-KEY")
                    self.assertEqual(client._session().request.call_count, 2)
                    client.limiter.check_blocked()
                    self.assertTrue(any(line.startswith("[领取-提交] 失败:") for line in logs))
                    self.assertFalse(any("频率限制-可重试" in line or "BiliRetryableResponseError" in line for line in logs))
                    if not asynchronous:
                        self.assertTrue(any("[重试-等待]" in line and "原因=[领取-提交] 失败:" in line for line in logs))

    def test_explicit_risk_defaults_to_stop_and_opt_in_retries(self):
        cases = [(412, {}), (429, {}),
                 *[(200, {"code": code}) for code in (-352, -412, -509, 202101)],
                 (200, {"code": 999, "message": "IP 访问异常"}),
                 (200, {"code": -702, "message": "IP异常"}),
                 (200, {"code": 999, "message": "当前账号行为异常，无法领奖"})]
        for status, payload in cases:
            for ignore in (False, True):
                with self.subTest(status=status, payload=payload, ignore=ignore):
                    client = self.client(ignore)
                    logs = []
                    client._session().request.side_effect = [response(payload, status), response(SUCCESS)]
                    if ignore:
                        _, key = client.claim_award("task", award_info=AWARD, max_retry=2,
                                                    retry_interval=0, log_callback=logs.append)
                        self.assertEqual(key, "TEST-KEY")
                        self.assertEqual(client._session().request.call_count, 2)
                        self.assertTrue(any("可能导致风控加剧" in line for line in logs))
                        client.limiter.check_blocked()
                    else:
                        with self.assertRaises(BiliRateLimitError):
                            client.claim_award("task", award_info=AWARD, max_retry=2, retry_interval=0)
                        self.assertEqual(client._session().request.call_count, 1)
                        with self.assertRaises(BiliRateLimitError):
                            client.limiter.check_blocked()

    def test_frequency_and_ignored_risk_respect_attempt_budget(self):
        for ignore, code in ((False, -705), (True, -412)):
            client = self.client(ignore)
            client._session().request.return_value = response({"code": code})
            with self.assertRaisesRegex(BiliRewardError, "最大重试次数"):
                client.claim_award("task", award_info=AWARD, max_retry=3, retry_interval=0)
            self.assertEqual(client._session().request.call_count, 3)

    def test_cancellation_interrupts_frequency_retry_wait(self):
        client = self.client()
        control = ClaimExecutionControl()
        client._session().request.return_value = response({"code": -705})
        def log(line):
            if "[重试-等待]" in line:
                control.cancel()
        with self.assertRaises(BiliRewardCancelledError):
            client.claim_award("task", award_info=AWARD, max_retry=10, retry_interval=30,
                               claim_control=control, log_callback=log)
        self.assertEqual(client._session().request.call_count, 1)

    def test_duration_interrupts_frequency_and_ignored_risk_retry_wait(self):
        for ignore, code in ((False, -705), (True, -412)):
            with self.subTest(ignore=ignore, code=code):
                client = self.client(ignore)
                client._session().request.return_value = response({"code": code})
                with self.assertRaises(BiliRewardTimeoutError):
                    client.claim_award("task", award_info=AWARD, max_retry=None,
                                       duration_seconds=0.03, retry_interval=30)
                self.assertEqual(client._session().request.call_count, 1)

    def test_setup_requests_retry_and_exhaust_bounded_window(self):
        for ignore, code in ((False, -702), (False, -705), (True, -412)):
            with self.subTest(ignore=ignore, code=code):
                client = self.client(ignore)
                client._session().request.side_effect = [response({"code": code}), response({"code": 0})]
                with patch("core.client.MISSION_INFO_RETRY_INTERVAL", 0.001):
                    self.assertEqual(client._request_json(NAV_URL), {"code": 0})
                self.assertEqual(client._session().request.call_count, 2)
                client._session().request.side_effect = None
                client._session().request.return_value = response({"code": code})
                with (patch("core.client.MISSION_INFO_RETRY_SECONDS", 0),
                      self.assertRaises(BiliRetryableResponseError)):
                    client._request_json(NAV_URL)

    def test_login_worker_forwards_risk_option_to_client_creation(self):
        for ignore in (False, True):
            with self.subTest(ignore=ignore), tempfile.TemporaryDirectory() as root:
                service = RewardService(root)
                try:
                    with patch.object(service, "_client") as create:
                        LoginWorker(service, RunSettings(ignore_risk_control=ignore)).run()
                    self.assertEqual(create.call_args.args[0].ignore_risk_control, ignore)
                finally:
                    service.close()

    def test_incomplete_award_info_logs_and_retries_until_complete(self):
        client = self.client()
        logs = []
        valid = {
            "code": 0,
            "data": {
                "act_id": "act-1",
                "act_name": "活动",
                "task_name": "任务",
                "reward_info": {"award_name": "奖励"},
            },
        }
        client._session().request.side_effect = [
            response({"code": 0, "data": {"act_id": "act-1", "act_name": "   ", "reward_info": None}}),
            response({"code": 0, "data": []}),
            response(valid),
        ]
        with patch("core.client.MISSION_INFO_RETRY_INTERVAL", 0.001):
            info = client.get_award_info("task", log_callback=logs.append, retry_seconds=2.0)
        self.assertEqual(info, AwardInfo("act-1", "活动", "任务", "奖励"))
        self.assertEqual(client._session().request.call_count, 3)
        self.assertTrue(any(
            "[领取-任务信息] 失败: 奖励信息字段不完整" in line
            and "缺失=act_name,task_name,award_name" in line
            and "reward_info类型=NoneType" in line
            for line in logs
        ))
        self.assertTrue(any("data类型=list" in line for line in logs))
        self.assertTrue(any("[重试-等待]" in line for line in logs))

    def test_award_info_retry_window_bounds_incomplete_and_underlying_retries(self):
        client = self.client()
        client._session().request.return_value = response({"code": 0, "data": {}})
        with patch("core.client.MISSION_INFO_RETRY_INTERVAL", 0.01):
            with self.assertRaisesRegex(BiliAwardInfoIncompleteError, "奖励信息字段不完整.*act_id"):
                client.get_award_info("task", retry_seconds=0.035)
        self.assertGreaterEqual(client._session().request.call_count, 2)

        client_freq = self.client()
        client_freq._session().request.return_value = response({"code": -705, "message": "请求过于频繁"})
        with patch("core.client.MISSION_INFO_RETRY_INTERVAL", 0.01):
            with self.assertRaises(BiliRetryableResponseError):
                client_freq.get_award_info("task", retry_seconds=0.035)
        self.assertGreaterEqual(client_freq._session().request.call_count, 2)
        self.assertLess(client_freq._session().request.call_count, 10)

    def test_refresh_prepared_task_fallback_scope_and_budget_deduction(self):
        with tempfile.TemporaryDirectory() as root:
            service = RewardService(root)
            try:
                client = self.client()
                client.ensure_logged_in = Mock(return_value={"mid": 123})
                logger = Mock()
                task = PreparedLinkTask(0, "", "task", ClaimOptions("task"), client, AWARD, logger)

                for recoverable in (
                    BiliAwardInfoIncompleteError("奖励信息字段不完整"),
                    BiliRequestError("网络请求失败"),
                    BiliRetryableResponseError("code=-705"),
                ):
                    with self.subTest(recoverable=type(recoverable).__name__):
                        logger.reset_mock()
                        client.get_award_info = Mock(side_effect=recoverable)
                        service.refresh_prepared_task(task, retry_seconds=1.0)
                        self.assertEqual(task.award_info, AWARD)
                        self.assertTrue(any("沿用已获取的奖励信息" in call.args[0] for call in logger.log.call_args_list))

                # If login verification consumes the whole warmup budget, skip optional award refresh.
                logger.reset_mock()
                client.get_award_info = Mock()
                service.refresh_prepared_task(task, retry_seconds=0.0)
                client.get_award_info.assert_not_called()
                self.assertTrue(any("预热预算已耗尽" in call.args[0] for call in logger.log.call_args_list))

                for fatal in (
                    BiliRewardError("[领取-任务信息] 失败: code=-400, message=参数错误"),
                    BiliCookieInvalidError("code=-101"),
                    BiliRateLimitError("[限流] 202101"),
                    BiliRewardCancelledError("[任务] 已取消"),
                ):
                    with self.subTest(fatal=type(fatal).__name__):
                        client.get_award_info = Mock(side_effect=fatal)
                        with self.assertRaises(type(fatal)):
                            service.refresh_prepared_task(task, retry_seconds=1.0)
            finally:
                service.close()
