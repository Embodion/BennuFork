"""Evaluation loop for press_by_number_program (template loop, one action per inference).

The observation is re-read if the camera buffer is not ready (``get_obs`` costs
no step budget), and ``is_episode_end`` is polled exactly as in the template so
the env's success/step counters behave as in the reference loop.
"""


def _valid_obs(TASK_ENV, retries=3):
    obs = TASK_ENV.get_obs()
    for _ in range(retries):
        if obs is not None:
            break
        obs = TASK_ENV.get_obs()
    return obs


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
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
            TASK_ENV.take_action_batch([a[action_idx] for a in actions], env_idx_list)
            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break
            running = set(TASK_ENV.get_running_env_idx_list())
            keep = [i for i, e in enumerate(env_idx_list) if e in running]
            actions = [actions[i] for i in keep]
            env_idx_list = [env_idx_list[i] for i in keep]
            model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list))
