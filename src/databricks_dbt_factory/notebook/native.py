with _environment(WorkspaceClient()) as _parsed:
    runner, _ = _load_runner()
    result = _run_commands(runner)
