import sys

from fx_trader.streams import prepare_streams


def test_missing_streams_go_to_the_log_file(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "startup.err.log"
    # 画面のないpythonwでは、標準出力と標準エラーがない
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    prepare_streams(path)
    print("出力")
    print("失敗の理由", file=sys.stderr)
    sys.stdout.close()
    monkeypatch.undo()
    assert path.read_text(encoding="utf-8") == "出力\n失敗の理由\n"


def test_existing_streams_are_kept(tmp_path, monkeypatch):
    class Stream:
        encoding = None

        def reconfigure(self, *, encoding):
            self.encoding = encoding

    out, err = Stream(), Stream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    prepare_streams(tmp_path / "unused.log")
    assert (sys.stdout, out.encoding, err.encoding) == (out, "utf-8", "utf-8")
    assert not (tmp_path / "unused.log").exists()
