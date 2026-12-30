from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_loads_and_looks_up_a_customer():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    box = app.selectbox(key="customer")
    box.set_value(int(box.options[0])).run()
    assert not app.exception
    assert app.metric[2].value in ("Target", "Skip")
