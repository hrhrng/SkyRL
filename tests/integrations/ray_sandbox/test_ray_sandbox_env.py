"""RaySandboxEnvironment without a sandbox: replayed Dockerfiles and the CPUs a sandbox sees."""

import asyncio
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")
pytest.importorskip("dockerfile_parse")
pytest.importorskip("ray.experimental.sandbox", reason="needs Ray >= 2.61")

from harbor.models.task.config import EnvironmentConfig  # noqa: E402
from harbor.models.trial.paths import TrialPaths  # noqa: E402

from skyrl.integration.ray_sandbox import actor, harbor_env  # noqa: E402

TMAX = """FROM --platform=linux/amd64 hamishi740/swerl-tmax-v3:618e344e0172
USER root
RUN mkdir -p /workspace /output && \\
    ([ -d /app ] || ln -sf /workspace /app)
WORKDIR /app
"""


def make_env(tmp_path, dockerfile, **config):
    (tmp_path / "Dockerfile").write_text(dockerfile)
    return harbor_env.RaySandboxEnvironment(
        environment_dir=tmp_path,
        environment_name="t",
        session_id="t__0",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(**config),
    )


class FakeSandbox:
    """Records exec calls the way the actor handle takes them."""

    def __init__(self, exit_code=0):
        self.calls = []

        async def remote(command, **kwargs):
            self.calls.append((command[-1], kwargs["cwd"], kwargs["user"]))
            return SimpleNamespace(exit_code=exit_code, stdout="", stderr="boom")

        self.exec = SimpleNamespace(remote=remote)


def test_dockerfile_steps_run_in_order_before_the_workdir_exists(tmp_path):
    env = make_env(tmp_path, TMAX, workdir="/app")
    assert env._image == "hamishi740/swerl-tmax-v3:618e344e0172"
    assert env._workdir() is None  # else runsc creates /app before the RUN that links it
    env._sb = FakeSandbox()
    asyncio.run(env._run_dockerfile_steps())
    (run, run_cwd, run_user), workdir = env._sb.calls
    assert "ln -sf /workspace /app" in run and (run_cwd, run_user) == (None, "root")
    assert workdir == ("mkdir -p /app", "/", "root")


def test_a_failed_step_fails_the_start(tmp_path):
    env = make_env(tmp_path, TMAX)
    env._sb = FakeSandbox(exit_code=1)
    with pytest.raises(RuntimeError, match="RUN mkdir.*exit code 1: boom"):
        asyncio.run(env._run_dockerfile_steps())


@pytest.mark.parametrize(
    "line", ["COPY a /a", "ENV A=1", "FROM other", 'RUN ["a"]', "RUN --mount=type=cache,target=/c a"]
)
def test_a_dockerfile_that_needs_a_build_is_rejected(tmp_path, line):
    with pytest.raises(FileNotFoundError, match="prebuilt image"):
        make_env(tmp_path, f"FROM base\n{line}\n")


def test_docker_image_wins_over_the_dockerfile(tmp_path):
    env = make_env(tmp_path, TMAX, docker_image="prebuilt:1")
    assert env._image == "prebuilt:1" and env._dockerfile_steps == []
    assert env._workdir() == "/app"


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="needs 4 CPUs")
@pytest.mark.parametrize("cpus, seen", [(1, 2), (2.5, 3), (0, None)])
def test_cpu_affinity_is_set_for_the_block_only(cpus, seen):
    before = os.sched_getaffinity(0)
    with actor._cpu_affinity(cpus):
        assert len(os.sched_getaffinity(0)) == (seen or len(before))
    assert os.sched_getaffinity(0) == before
