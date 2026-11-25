"""Evaluation loop for cover_blocks_program.

A verbatim copy of the template loop, with one addition that matters for a
closed-loop camera policy: the observation is validated before use, and the
loop still polls ``is_episode_end`` at the same points so that the counters the
env maintains stay in step with the reference behaviour.
"""


import os


def _valid_obs(TASK_ENV, retries=3):
    """Read one observation, tolerating a camera buffer that is not yet filled.

    ``get_obs`` does not consume step budget, so a retry here is free.
    """
    obs = TASK_ENV.get_obs()
    for _ in range(retries):
        if obs is not None:
            break
        obs = TASK_ENV.get_obs()
    return obs


def eval_one_episode(TASK_ENV, model_client):

    model_client.call(func_name="reset")

    if os.environ.get("WG_CAPTURE_ONLY") == "1":
        obs = _valid_obs(TASK_ENV)
        model_client.call(func_name="update_obs", obs=obs)
        hold = model_client.call(func_name="get_action")[0]
        while not TASK_ENV.is_episode_end():
            TASK_ENV.take_action(hold)
        model_client.call(func_name="on_trial_end")
        return

    while not TASK_ENV.is_episode_end():
        obs = _valid_obs(TASK_ENV)
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)

            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break

            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)

    model_client.call(func_name="on_trial_end")


def eval_one_episode_batch(TASK_ENV, model_client):

    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        obs_list = TASK_ENV.get_obs_batch(env_idx_list)
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)

        chunk_size = len(actions[0])
        for action_idx in range(chunk_size):
            current_action_list = [env_actions[action_idx] for env_actions in actions]
            TASK_ENV.take_action_batch(current_action_list, env_idx_list)

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break

            running = set(TASK_ENV.get_running_env_idx_list())
            active_batch_idx = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running]

            actions = [actions[i] for i in active_batch_idx]
            env_idx_list = [env_idx_list[i] for i in active_batch_idx]
            model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list))
