from pydantic_evals import Case, Dataset


def test_build_tasks_to_run_repeat_one() -> None:
    dataset = Dataset(
        name='test',
        cases=[Case(name='a', inputs={'x': 1}), Case(inputs={'x': 2})],
    )
    tasks = dataset._build_tasks_to_run(repeat=1)
    assert [t[1] for t in tasks] == ['a', 'Case 2']
    assert all(t[2] is None for t in tasks)


def test_build_tasks_to_run_repeat_multiple() -> None:
    dataset = Dataset(
        name='test',
        cases=[Case(name='a', inputs={'x': 1}), Case(inputs={'x': 2})],
    )
    tasks = dataset._build_tasks_to_run(repeat=3)
    expected_report_names = [
        'a [1/3]',
        'a [2/3]',
        'a [3/3]',
        'Case 2 [1/3]',
        'Case 2 [2/3]',
        'Case 2 [3/3]',
    ]
    expected_source_names = ['a', 'a', 'a', 'Case 2', 'Case 2', 'Case 2']
    assert [t[1] for t in tasks] == expected_report_names
    assert [t[2] for t in tasks] == expected_source_names


def test_build_tasks_to_run_empty() -> None:
    dataset = Dataset(name='test', cases=[])
    assert dataset._build_tasks_to_run(repeat=1) == []
    assert dataset._build_tasks_to_run(repeat=2) == []
