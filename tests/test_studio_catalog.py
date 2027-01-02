"""Small public metadata fixtures for model discovery. No network or model files."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools import studio_catalog as catalog

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
HF_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
MS_REV = "186d8559ad54c32cf47dc3a8225f993742c507b8"
DIGEST = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
OID = "0dbb1612" + "3" * 32


def envelope(data):
    return dict(Code=200, Success=True, Message="success", Data=data)


def hf_model():
    return dict(sha=HF_REV, private=False, gated=False)


def hf_files():
    # Representative real API shape: LFS .oid is payload SHA-256, Git .oid
    # is the pointer ID on LFS files and a blob ID on ordinary files.
    return [
        dict(type="directory", path="sub", size=0, oid="C" * 40),
        dict(type="file", path="model.safetensors", size=988097824, oid="D" * 40,
             lfs=dict(oid=DIGEST, size=988097824, pointerSize=134), xetHash="e" * 64),
        dict(type="file", path="config.json", size=659, oid=OID),
        dict(type="file", path="sub/tokenizer.json", size=0, oid="b" * 40),
    ]


def ms_revisions():
    return envelope(dict(RevisionMap=dict(Branches=[dict(Revision="master", Sha=MS_REV),
                                                    dict(Revision="pr/old", Sha="c" * 40)], Tags=[])))


def ms_files():
    return envelope(dict(Files=[
        dict(Type="tree", Path="sub"),
        dict(Type="blob", Path="model.safetensors", Size=988097824, Sha256=DIGEST, IsLFS=True,
             Revision="13448952dbdab7a1627d0680ecd207535d889a23"),
        dict(Type="blob", Path="config.json", Size=659, Sha256="a" * 64, IsLFS=False),
        dict(Type="blob", Path="sub/tokenizer.json", Size=0, Sha256="f" * 64, IsLFS=False),
    ]))


class CatalogTest(unittest.TestCase):
    def fixture(self, *, hf=None, ms=None, missing_ms=False):
        requests = []

        def read(url, deadline):
            requests.append(url)
            path = urlsplit(url).path
            if path.endswith("/revision/main"):
                return hf_model(), ""
            if path.endswith("/tree/" + HF_REV):
                return hf_files() if hf is None else hf, ""
            if path.endswith("/revisions"):
                if missing_ms:
                    raise HTTPError(url, 404, "", {}, None)
                return ms_revisions(), ""
            if path.endswith("/repo/files"):
                return ms_files() if ms is None else ms, ""
            raise AssertionError(url)

        with patch.object(catalog, "_json", side_effect=read), patch.object(catalog, "_small_sha256", return_value=None):
            result = catalog.lookup(REPO)
        return result, requests

    def test_verified_mirrors_and_pinned_urls(self):
        result, requests = self.fixture()
        self.assertEqual(result["repo"], REPO)
        hf = {f["path"]: f for f in result["sources"]["huggingface"]["files"]}
        self.assertEqual((hf["model.safetensors"]["algorithm"], hf["model.safetensors"]["digest"]), ("sha256", DIGEST))
        self.assertEqual((hf["config.json"]["algorithm"], hf["config.json"]["digest"]), ("git-sha1", OID))
        self.assertEqual(catalog.comparison(result, ["model.safetensors"])["status"], "equal")
        plan = catalog.plan(result, ["model.safetensors"])
        self.assertEqual(plan["sources"], list(catalog.SOURCES))
        self.assertEqual(plan["revisions"], {"huggingface": HF_REV, "modelscope": MS_REV})
        file = plan["files"][0]
        self.assertEqual(file["algorithm"], "sha256")
        self.assertEqual(file["digest"], DIGEST)
        self.assertIsNone(file["git_oid"])
        self.assertEqual(plan["size"], 988097824)
        self.assertEqual(file["urls"]["huggingface"], f"https://huggingface.co/{REPO}/resolve/{HF_REV}/model.safetensors")
        self.assertEqual(parse_qs(urlsplit(file["urls"]["modelscope"]).query), {
            "Revision": [MS_REV], "FilePath": ["model.safetensors"],
        })
        self.assertTrue(any(f"/tree/{HF_REV}" in url for url in requests))
        self.assertTrue(any(f"Revision={MS_REV}" in url for url in requests))

    def test_missing_sha_manual_only_and_git_blob_not_lfs_oid(self):
        result, _ = self.fixture()
        selected = ["model.safetensors", "config.json", "sub/tokenizer.json"]
        self.assertEqual(catalog.comparison(result, selected)["status"], "unknown")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            catalog.plan(result, selected)
        manual = catalog.plan(result, selected, "huggingface")
        self.assertEqual(manual["sources"], ["huggingface"])
        self.assertEqual(list(manual["files"][0]["urls"]), ["huggingface"])
        self.assertEqual([(f["algorithm"], f["digest"]) for f in manual["files"]],
                         [("sha256", DIGEST), ("git-sha1", OID), ("git-sha1", "b" * 40)])
        self.assertEqual(catalog.plan(result, selected, "modelscope")["files"][1]["algorithm"], "sha256")

    def test_different_hash_size_or_path_never_auto(self):
        for key, value in (("Sha256", "a" * 64), ("Size", 988097825), ("Path", "other.safetensors")):
            ms = ms_files()
            ms["Data"]["Files"][1][key] = value
            result, _ = self.fixture(ms=ms)
            self.assertEqual(catalog.comparison(result, ["model.safetensors"])["status"], "different")
            with self.assertRaisesRegex(ValueError, "手动"):
                catalog.plan(result, ["model.safetensors"])
            self.assertEqual(catalog.plan(result, ["model.safetensors"], "huggingface")["files"][0]["digest"], DIGEST)

    def test_one_source_fails_without_silently_choosing(self):
        result, _ = self.fixture(missing_ms=True)
        self.assertIn("404", result["sources"]["modelscope"]["error"])
        self.assertEqual(catalog.comparison(result, ["model.safetensors"])["status"], "single")
        with self.assertRaisesRegex(ValueError, "手动"):
            catalog.plan(result, ["model.safetensors"])
        catalog.plan(result, ["model.safetensors"], "huggingface")

    def test_unavailable_digest_explicit_selection_refused(self):
        malformed = hf_files()
        malformed[1]["lfs"]["oid"] = None
        result, _ = self.fixture(hf=malformed)
        self.assertEqual(catalog.comparison(result, ["model.safetensors"])["status"], "unknown")
        with self.assertRaisesRegex(ValueError, "缺少可验证"):
            catalog.plan(result, ["model.safetensors"], "huggingface")
        only_xet = hf_files()
        del only_xet[1]["lfs"]
        result, _ = self.fixture(hf=only_xet)
        with self.assertRaisesRegex(ValueError, "缺少可验证"):
            catalog.plan(result, ["model.safetensors"], "huggingface")

    def test_malformed_metadata_rejected_source_only(self):
        for change in ({"size": True}, {"size": -1}, {"path": "CON.txt"}, {"type": "unknown"},
                       {"lfs": {"oid": DIGEST, "size": 3}}):
            hf = hf_files()
            hf[1].update(change)
            result, _ = self.fixture(hf=hf)
            self.assertIn("error", result["sources"]["huggingface"])
            self.assertNotIn("error", result["sources"]["modelscope"])

    def test_cross_platform_paths_and_collisions(self):
        self.assertEqual(catalog.valid_path("模型/参数 #&.json"), "模型/参数 #&.json")
        for path in ("/absolute", "a//b", "a/../b", "a\\b", "a:x", "a.", "a /b",
                     "a/CON.txt", "LPT².md", "NUL .dat", ".git/config", ".AE-PARTS/a",
                     ".ae-download.lock", ".ae-cache/x", "b\u0000", "b\u202e.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                catalog.valid_path(path)
        for paths in (["x", "x"], ["a", "A"], ["foo", "foo/bar"], ["foo/X", "Foo/y"],
                      ["café", "cafe\u0301"]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                catalog.validate_paths(paths)
        catalog.validate_paths(["sub/x", "sub/y"])
        for bad in ("https://huggingface.co/a/b", "a/../b", "a/b?x=y", "a/NUL", "a/.git", "a"):
            with self.subTest(repo=bad), self.assertRaises(ValueError):
                catalog.valid_repo(bad)
        url = catalog.file_url("huggingface", REPO, HF_REV, "模型/参数 #&.json")
        self.assertNotIn(" ", url)
        self.assertNotIn("#", url)
        with self.assertRaisesRegex(ValueError, "提交版本"):
            catalog.file_url("huggingface", REPO, "main", "config.json")

    def test_no_client_path_injection_or_duplicate_selection(self):
        result, _ = self.fixture()
        for paths in ([], ["unknown"], ["../a"], ["config.json", "config.json"], ["config.json", 0]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                catalog.plan(result, paths, "huggingface")
        with self.assertRaises(ValueError):
            catalog.plan(result, ["model.safetensors"], "https://example.org")

    def test_hf_pagination_opaque_cursor_rebuilt_and_duplicates_rejected(self):
        path = f"/api/models/{REPO}/tree/{HF_REV}"
        next_link = f'<https://huggingface.co{path}?expand=false&recursive=true&cursor=opaque%3D>; rel="next"'
        pages = [(hf_model(), ""), (hf_files()[:2], next_link), (hf_files()[2:], "")]
        with patch.object(catalog, "_json", side_effect=pages) as read:
            manifest = catalog._huggingface(REPO)
        self.assertEqual(len(manifest["files"]), 3)
        query = parse_qs(urlsplit(read.call_args.args[0]).query)
        self.assertEqual(query, {"recursive": ["true"], "expand": ["false"], "cursor": ["opaque="]})
        with patch.object(catalog, "_json", side_effect=[(hf_model(), ""), (hf_files()[:2], next_link),
                                                        (hf_files()[2:], next_link)]):
            with self.assertRaisesRegex(ValueError, "分页重复"):
                catalog._huggingface(REPO)
        with patch.object(catalog, "_json", side_effect=[(hf_model(), ""), (hf_files()[:2], next_link),
                                                        (hf_files()[:2], "")]):
            with self.assertRaisesRegex(ValueError, "冲突"):
                catalog._huggingface(REPO)

    def test_hf_pagination_never_uses_external_or_different_manifest(self):
        path = f"/api/models/{REPO}/tree/{HF_REV}"
        for target in ("https://example.org" + path + "?cursor=x",
                       "https://huggingface.co/api/models/other/repo/tree/" + HF_REV + "?cursor=x",
                       "http://huggingface.co" + path + "?cursor=x",
                       "https://huggingface.co" + path + "?cursor=x&cursor=y"):
            link = f'<{target}>; rel="next"'
            with patch.object(catalog, "_json", side_effect=[(hf_model(), ""), (hf_files(), link)]) as read:
                with self.assertRaisesRegex(ValueError, "分页"):
                    catalog._huggingface(REPO)
                self.assertEqual(read.call_count, 2)
        redirect = catalog._HubRedirect()
        for target in ("https://other.example/api/models/repo", "http://huggingface.co/api/models/repo",
                       "https://huggingface.co/example"):
            with self.assertRaisesRegex(ValueError, "跳转"):
                redirect.redirect_request(Request(f"https://huggingface.co{path}"), None, 302, "", {}, target)

    def test_lookup_limits(self):
        with patch.object(catalog, "MAX_FILES", 1):
            result, _ = self.fixture()
            self.assertIn("error", result["sources"]["huggingface"])
            self.assertIn("error", result["sources"]["modelscope"])
        path = f"/api/models/{REPO}/tree/{HF_REV}"
        link = f'<https://huggingface.co{path}?cursor=x>; rel="next"'
        with patch.object(catalog, "MAX_PAGES", 1), patch.object(catalog, "_json", side_effect=[
                (hf_model(), ""), (hf_files(), link)]):
            with self.assertRaisesRegex(ValueError, "页数"):
                catalog._huggingface(REPO)

    def test_metadata_read_size_limit(self):
        class Response(BytesIO):
            headers = {}
        body = json.dumps({"data": "x" * 100}).encode()
        with patch.object(catalog, "MAX_JSON", 16), patch.object(catalog, "build_opener") as opener:
            opener.return_value.open.return_value = Response(body)
            with self.assertRaisesRegex(ValueError, "过大"):
                catalog._json("https://huggingface.co/api/models/repo", catalog.monotonic() + 1)

    def test_supplemental_hash_uses_verified_git_bytes_not_counterpart_claim(self):
        class Response(BytesIO):
            status = 200
            headers = {"Content-Length": "3"}

        data = b"abc"
        git = hashlib.sha1(b"blob 3\0" + data).hexdigest()
        sha = hashlib.sha256(data).hexdigest()
        file = catalog._file("config.json", 3, git_oid=git)
        ms = catalog._file("config.json", 3, sha256=sha)
        sources = {"huggingface": {"revision": HF_REV, "files": [file]},
                   "modelscope": {"revision": MS_REV, "files": [ms]}}
        with patch.object(catalog, "_download_open", return_value=Response(data)) as opener:
            catalog._complete_small_hashes(REPO, sources)
        self.assertEqual(opener.call_args.args[0].full_url,
                         f"https://huggingface.co/{REPO}/resolve/{HF_REV}/config.json")
        self.assertEqual(opener.call_args.args[0].get_header("Accept-encoding"), "identity")
        self.assertEqual((file["sha256"], file["git_oid"], file["algorithm"], file["sha256_origin"]),
                         (sha, git, "sha256", "computed_git_blob"))
        lookup = {"repo": REPO, "sources": sources}
        self.assertEqual(catalog.comparison(lookup, ["config.json"])["status"], "equal")
        self.assertEqual(catalog.plan(lookup, ["config.json"])["files"][0]["digest"], sha)
        # Exact Git content verifies, but differs from the other source.
        file = catalog._file("config.json", 3, git_oid=git)
        sources["huggingface"]["files"] = [file]
        sources["modelscope"]["files"] = [catalog._file("config.json", 3, sha256="a" * 64)]
        with patch.object(catalog, "_download_open", return_value=Response(data)):
            catalog._complete_small_hashes(REPO, sources)
        self.assertEqual(file["sha256"], sha)
        self.assertEqual(catalog.comparison(lookup, ["config.json"])["status"], "different")

    def test_supplemental_hash_failed_body_stays_git_only(self):
        class Response(BytesIO):
            status = 200
            headers = {}

        git = hashlib.sha1(b"blob 3\0abc").hexdigest()
        file = catalog._file("config.json", 3, git_oid=git)
        for body in (b"abd", b"ab", b"abcd"):
            with self.subTest(body=body), patch.object(catalog, "_download_open", return_value=Response(body)):
                self.assertIsNone(catalog._small_sha256(REPO, HF_REV, file, catalog.monotonic() + 2))
        for headers in ({"Content-Encoding": "gzip"}, {"Content-Length": "bad"}, {"Content-Length": "4"}):
            response = Response(b"abc")
            response.headers = headers
            with patch.object(catalog, "_download_open", return_value=response):
                self.assertIsNone(catalog._small_sha256(REPO, HF_REV, file, catalog.monotonic() + 2))
        with patch.object(catalog, "_download_open", side_effect=TimeoutError()):
            self.assertIsNone(catalog._small_sha256(REPO, HF_REV, file, catalog.monotonic() + 2))
        with patch.object(catalog, "_download_open") as opener:
            self.assertIsNone(catalog._small_sha256(REPO, HF_REV, file, catalog.monotonic() - 1))
            opener.assert_not_called()
        self.assertIsNone(file["sha256"])

    def test_supplemental_hash_limits_and_only_known_support_files(self):
        hf = [
            catalog._file("config.json", 3, git_oid=OID),
            catalog._file("a/config.json", 5, git_oid=OID),
            catalog._file("b/config.json", 3, git_oid=OID),
            catalog._file("c/config.json", 2, git_oid=OID),
            catalog._file("d/config.json", 2, git_oid=OID),
            catalog._file("tiny.safetensors", 1, git_oid=OID),  # Never weight payloads.
            catalog._file("payload.json", 1, git_oid=OID),    # Not a known support filename.
            catalog._file("tokenizer.json", 513 << 10, git_oid=OID),
            catalog._file("generation_config.json", 1, git_oid=OID),
            catalog._file("tokenizer_config.json", 1, git_oid=OID),
            catalog._file("preprocessor_config.json", 1, sha256=DIGEST),
        ]
        ms = [catalog._file(f["path"], f["size"], sha256=DIGEST) for f in hf
              if f["path"] != "generation_config.json"]
        next(f for f in ms if f["path"] == "tokenizer_config.json")["size"] = 3
        sources = {"huggingface": {"revision": HF_REV, "files": hf},
                   "modelscope": {"revision": MS_REV, "files": ms}}
        with patch.object(catalog, "SMALL_TOTAL_LIMIT", 10), patch.object(catalog, "SMALL_COUNT_LIMIT", 2), \
                patch.object(catalog, "_small_sha256", return_value=None) as digest:
            catalog._complete_small_hashes(REPO, sources)
        # Order is deterministic; even failed reads reserve their byte budget.
        self.assertEqual(sorted(call.args[2]["path"] for call in digest.call_args_list),
                         ["a/config.json", "b/config.json"])
        # Eligibility, independent of small caps.
        with patch.object(catalog, "_small_sha256", return_value=None) as digest:
            catalog._complete_small_hashes(REPO, sources)
        self.assertEqual(sorted(call.args[2]["path"] for call in digest.call_args_list),
                         ["a/config.json", "b/config.json", "c/config.json", "config.json", "d/config.json"])

    def test_search_bounded_two_hub_suggestions(self):
        requests = []

        def read(url, deadline):
            requests.append(url)
            if "huggingface.co" in url:
                return ([{"id": REPO}, {"id": REPO}, {"id": "a/b", "private": True},
                         {"id": "c/d", "gated": "manual"}, {"id": "../bad"}, {"modelId": "org/valid"}], "")
            return ({"success": True, "data": {"models": [
                {"id": "org/ms-only"}, {"id": REPO}, {"id": "gated/ms", "gated": True},
            ]}}, "")

        with patch.object(catalog, "_json", side_effect=read):
            suggestions = catalog.search("qwen model")
        self.assertEqual(suggestions, [
            {"repo": REPO, "sources": ["huggingface", "modelscope"]},
            {"repo": "org/ms-only", "sources": ["modelscope"]},
            {"repo": "org/valid", "sources": ["huggingface"]},
        ])
        queries = {urlsplit(url).netloc: parse_qs(urlsplit(url).query) for url in requests}
        self.assertEqual(queries["huggingface.co"], {"search": ["qwen model"], "limit": [str(catalog.SEARCH_LIMIT)]})
        self.assertEqual(queries["modelscope.cn"], {"search": ["qwen model"], "page_number": ["1"],
                                                   "page_size": [str(catalog.SEARCH_LIMIT)]})

    def test_search_one_source_down_but_other_suggestions_survive(self):
        def read(url, deadline):
            if "huggingface.co" in url:
                raise TimeoutError()
            return ({"success": True, "data": {"models": [{"id": "org/ms-only"}]}}, "")
        with patch.object(catalog, "_json", side_effect=read):
            self.assertEqual(catalog.search("ms-only"), [{"repo": "org/ms-only", "sources": ["modelscope"]}])
        with patch.object(catalog, "_json", side_effect=TimeoutError()):
            with self.assertRaisesRegex(ValueError, "直接输入"):
                catalog.search("ms-only")


if __name__ == "__main__":
    unittest.main()
