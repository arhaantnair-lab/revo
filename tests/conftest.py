import os

# the tests must never change this computer's power settings
os.environ["REVO_POWER"] = "0"

# ... or pick a graphics processor on their own: a test that wants one asks
os.environ.setdefault("REVO_DEVICE", "cpu")
