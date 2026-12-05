import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import windows_launcher as launcher


class LauncherTests(unittest.TestCase):
    def test_shared_environment_installs_once_and_updates_when_requirements_change(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            requirements = root / "requirements.txt"
            requirements.write_text("Pillow>=10\n")
            commands = []

            def run(command, **kwargs):
                commands.append(command)
                if command[1:3] == ["-m", "venv"]:
                    python = Path(command[-1]) / "Scripts/python.exe"
                    python.parent.mkdir(parents=True)
                    python.touch()

            with patch.dict(os.environ, {"LOCALAPPDATA": td}), \
                 patch.object(launcher, "REQUIREMENTS", requirements), \
                 patch.object(launcher.subprocess, "run", side_effect=run):
                first = launcher.ensure_environment()
                self.assertEqual(first, root / "ParcelVision/venv/Scripts/python.exe")
                self.assertEqual(len(commands), 2)
                launcher.ensure_environment()
                self.assertEqual(len(commands), 2)
                requirements.write_text("Pillow>=11\n")
                launcher.ensure_environment()
                self.assertEqual(len(commands), 3)

    def test_occupied_first_port_uses_next_port(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 8790))
            sock.listen()
            self.assertEqual(launcher.available_port(), 8791)


if __name__ == "__main__":
    unittest.main()
