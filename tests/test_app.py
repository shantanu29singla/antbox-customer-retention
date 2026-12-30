from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def run_app():
    return AppTest.from_file(APP, default_timeout=90).run()


def metric(app, label):
    return next(m.value for m in app.metric if m.label == label)


def test_app_loads_and_looks_up_a_customer():
    app = run_app()
    assert not app.exception
    box = app.selectbox(key="customer")
    box.set_value(int(box.options[0])).run()
    assert not app.exception
    assert metric(app, "Decision") in ("Target", "Skip")


def test_sliders_change_the_headline():
    app = run_app()
    assert metric(app, "Customers to target") == "333"
    next(s for s in app.slider if s.label == "Budget").set_value(1500).run()
    assert not app.exception
    assert metric(app, "Customers to target") == "100"


def test_app_copes_when_nobody_is_worth_targeting():
    app = run_app()
    next(s for s in app.slider if s.label == "Save rate (%)").set_value(1).run()
    next(s for s in app.slider if s.label == "Offer cost per customer").set_value(50).run()
    assert not app.exception
