"""Exercise monitoring outcomes without a phone, installation, or real sleeps."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "mcp-deploy-verify.sh"


class DeployVerificationTests(unittest.TestCase):
    def run_watch(self, states):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mock = root / "xcrun"
            mock.write_text("""#!/usr/bin/env python3
import os, pathlib, sys
if 'processes' not in sys.argv:
    sys.exit(0)
counter = pathlib.Path(os.environ['PROBE_COUNTER'])
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
states = os.environ['PROBE_STATES'].split(',')
state = states[min(n, len(states) - 1)]
if state == 'unavailable':
    print('Device connection interrupted', file=sys.stderr)
    sys.exit(1)
print('PID Executable Path')
if state == 'alive':
    print('1193 /private/var/containers/MCPZimChat.app/MCPZimChat')
""")
            mock.chmod(0o755)
            sleep = root / "sleep"
            sleep.write_text("#!/bin/sh\nexit 0\n")
            sleep.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}",
                       MCPZIM_WATCH_SECS="10", PROBE_COUNTER=str(root / "count"),
                       PROBE_STATES=','.join(states))
            return subprocess.run(["bash", str(SCRIPT), "watch"], env=env,
                                  capture_output=True, text=True, timeout=10)

    def test_alive(self):
        result = self.run_watch(["alive", "alive"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("RESULT: OK", result.stdout)

    def test_transient_connection_failure_is_not_an_app_exit(self):
        result = self.run_watch(["unavailable", "alive"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("app state unknown", result.stdout)
        self.assertNotIn("app died", result.stdout)

    def test_unavailable_final_query_is_inconclusive(self):
        result = self.run_watch(["alive", "unavailable"])
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("RESULT: INCONCLUSIVE", result.stdout)
        self.assertNotIn("RESULT: OK", result.stdout)

    def test_successful_query_without_app_is_a_failure(self):
        result = self.run_watch(["missing"])
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("app NOT RUNNING", result.stdout)

    def run_deploy(self, install_output, install_status):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mock = root / "xcrun"
            mock.write_text("""#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
if 'install' in args:
    print(os.environ['INSTALL_OUTPUT'])
    sys.exit(int(os.environ['INSTALL_STATUS']))
if 'launch' in args:
    print('Launched application with com.tiltastech.zimfo bundle identifier.')
    sys.exit(0)
if 'processes' in args:
    print('PID Executable Path')
    print('1193 /private/var/containers/MCPZimChat.app/MCPZimChat')
sys.exit(0)
""")
            mock.chmod(0o755)
            sleep = root / "sleep"
            sleep.write_text("#!/bin/sh\nexit 0\n")
            sleep.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}",
                       MCPZIM_WATCH_SECS="5", MCPZIM_APP_PATH=str(root / "MCPZimChat.app"),
                       INSTALL_OUTPUT=install_output, INSTALL_STATUS=str(install_status))
            return subprocess.run(["bash", str(SCRIPT), "deploy"], env=env,
                                  capture_output=True, text=True, timeout=20)

    def test_successful_install_is_launched_and_watched(self):
        result = self.run_deploy("App installed:\n  bundleID: com.tiltastech.zimfo", 0)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("install ok", result.stdout)
        self.assertIn("RESULT: OK", result.stdout)

    def test_rejected_install_is_not_reported_as_installed(self):
        # devicectl's failure text contains the word "installed"; only the exit
        # status tells a rejected build from a landed one.
        result = self.run_deploy(
            "ERROR: This app cannot be installed because its integrity could not be verified.", 1)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertNotIn("install ok", result.stdout)
        self.assertNotIn("RESULT: OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
