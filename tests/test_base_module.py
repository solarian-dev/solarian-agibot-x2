from pathlib import Path

from solarian.utils.configs import load_yaml, resolve_with_deployment
from solarian_agibot.base import AgibotBaseModule
from solarian_agibot.event import AgibotEvent

from solarian_agibot_x2.bridge import X2Bridge
from solarian_agibot_x2.module import X2BaseModule
from solarian_agibot_x2.transport import FakeTransport

TEMPLATES = Path(__file__).resolve().parents[1] / "solarian_agibot_x2" / "templates" / "modules"


def test_the_base_reports_a_takeover_once_and_resume_reaches_the_bridge(monkeypatch):
    data = resolve_with_deployment(load_yaml(TEMPLATES / "base.yaml"))
    data.pop("actuator_port", None)
    base = X2BaseModule(X2BaseModule.config_class(**data), "base")
    bridge = X2Bridge(FakeTransport())
    events = []
    monkeypatch.setattr(AgibotBaseModule, "control_step", lambda self: None)
    monkeypatch.setattr(base, "_bridge", lambda: bridge)
    monkeypatch.setattr(base, "emit", lambda event_type, **data: events.append((event_type, data)))

    base.control_step()
    bridge.operator = "rc"
    base.control_step()
    base.control_step()
    assert events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "rc"})]

    base._handle_resume_control(None, 0.0)
    base.control_step()

    assert bridge.operator is None
    assert events[-1] == (AgibotEvent.CONTROL_RESUMED, {})

    base._handle_hand_over(None, 0.0)
    base.control_step()

    assert events[-1] == (AgibotEvent.OPERATOR_TOOK_OVER, {"by": "hand_over"})
