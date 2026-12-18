"""Every driver alert code maps to an explicit backend alert type."""

from cyberwave.driver.cloud.alerts import ALERT_CODE_TO_ALERT_TYPE, AlertCode


def test_every_alert_code_has_an_explicit_backend_type():
    assert set(ALERT_CODE_TO_ALERT_TYPE) == set(AlertCode)


def test_robot_not_ready_is_3005_with_its_own_type():
    assert AlertCode.ROBOT_NOT_READY.value == 3005
    assert ALERT_CODE_TO_ALERT_TYPE[AlertCode.ROBOT_NOT_READY] == "robot_not_ready"
