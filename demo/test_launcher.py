"""Offline checks of workspace and shutdown safeguards."""

import json
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

import launcher
from desktop_worker import budget


def result(state="stopped", tasks="0", app_id="ap-test"):
    return SimpleNamespace(
        returncode=0,
        stdout=json.dumps(
            [
                {
                    "state": state,
                    "tasks": tasks,
                    "app_id": app_id,
                    "description": "swara-call",
                }
            ]
        ),
    )


class SafetyTest(unittest.TestCase):
    def test_guard(self):
        summary = SimpleNamespace(metered_cost=Decimal("28.00"), billed_cost=Decimal(0))
        self.assertEqual(budget(summary), 2)
        summary.metered_cost += Decimal("0.01")
        with self.assertRaises(ValueError):
            budget(summary)
        summary.metered_cost = Decimal(1)
        summary.billed_cost = Decimal("0.01")
        with self.assertRaises(ValueError):
            budget(summary)

    @patch("launcher.modal_cli")
    def test_never_stop_another_app(self, cli):
        cli.return_value = result("ephemeral", "1", "ap-other")
        self.assertFalse(launcher.confirm_stopped("ap-test"))
        cli.assert_called_once_with("app", "list", "--json")

    @patch("launcher.time.sleep")
    @patch("launcher.modal_cli")
    def test_stop_only_owned_app_then_verify(self, cli, sleep):
        cli.side_effect = [
            result("ephemeral", 1),
            None,
            result(tasks="1"),
            result(tasks="0"),
        ]
        self.assertTrue(launcher.confirm_stopped("ap-test"))
        self.assertEqual(cli.call_args_list[1].args, ("app", "stop", "-y", "ap-test"))
        self.assertEqual(cli.call_count, 4)

    @patch("launcher.modal_cli")
    def test_stopped_integer_tasks(self, cli):
        cli.return_value = result(tasks=0)
        self.assertTrue(launcher.confirm_stopped("ap-test"))

    def test_renew_once(self):
        ctl = launcher.Controller()
        with patch.object(
            ctl, "launch", side_effect=["expired", "signed_in", "closed"]
        ) as launch:
            ctl.manage()
            self.assertEqual(
                [x.args[0] for x in launch.call_args_list], [False, True, False]
            )
            self.assertTrue(ctl.events.get_nowait()["confirmed"])
