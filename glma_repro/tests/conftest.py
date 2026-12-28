import json
from pathlib import Path
import pytest

@pytest.fixture(scope='session')
def report():
    result={'scope':'Core mathematical fixtures plus newly executed offline reproduction pipeline/baseline tests; NOT recovered manuscript results', 'metrics':{}}
    yield result
    (Path(__file__).resolve().parents[1]/'verification.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def pytest_sessionfinish(session,exitstatus):
    path=Path(__file__).resolve().parents[1]/'verification.json'
    data=json.loads(path.read_text()) if path.exists() else {}
    data.update({'pytest_exitstatus':int(exitstatus),'tests_collected':session.testscollected,'tests_failed':session.testsfailed})
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
