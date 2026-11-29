import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from sim.viewer import make_handler, read_rows


def write(path, rows, tail=""):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + tail)


def test_reads_from_index(tmp_path):
    p = tmp_path / "t.jsonl"
    write(p, [{"t": i} for i in range(5)])
    assert [r["t"] for r in read_rows(p, 3)] == [3, 4]


# The demo writes the trace while the viewer polls it: the last line may be
# half written. It must be skipped now and served whole on the next poll.
def test_half_written_last_line_waits_for_the_next_poll(tmp_path):
    p = tmp_path / "t.jsonl"
    write(p, [{"t": 0}, {"t": 1}], tail='{"t": 2, "dro')
    assert [r["t"] for r in read_rows(p, 0)] == [0, 1]
    write(p, [{"t": 0}, {"t": 1}, {"t": 2, "drone": [0, 0, 5]}])
    assert [r["t"] for r in read_rows(p, 2)] == [2]


def test_missing_file_is_no_rows_yet(tmp_path):
    assert read_rows(tmp_path / "not-yet.jsonl", 0) == []


@pytest.fixture
def server(tmp_path):
    p = tmp_path / "t.jsonl"
    write(p, [{"t": 0.0}, {"t": 0.1}])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(p))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def test_page_and_rows_are_served(server):
    status, ctype, body = get(server + "/")
    assert status == 200 and ctype.startswith("text/html") and b"<canvas" in body
    status, ctype, body = get(server + "/rows?since=1")
    assert status == 200 and json.loads(body) == {"since": 1, "rows": [{"t": 0.1}]}


@pytest.mark.parametrize("since", ["abc", "1.5", "1e3"])
def test_bad_since_is_400_not_a_crash(server, since):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server + f"/rows?since={since}")
    assert e.value.code == 400


def test_empty_since_reads_from_start(server):
    # `?since=` with no value is the same as leaving it out
    assert len(json.loads(get(server + "/rows?since=")[2])["rows"]) == 2


def test_negative_since_reads_from_start(server):
    assert len(json.loads(get(server + "/rows?since=-5")[2])["rows"]) == 2


def test_unknown_path_is_404_and_no_file_access(server):
    for path in ("/../../etc/passwd", "/viewer.py", "/t.jsonl"):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(server + path)
        assert e.value.code == 404


def test_viewer_binds_to_localhost_only():
    src = open("sim/viewer.py").read()
    assert 'ThreadingHTTPServer(("127.0.0.1"' in src and "0.0.0.0" not in src
