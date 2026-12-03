"""Pipeline de dados sem rede nem GPU: schema, Wikipédia, síntese (parsing/filtros), mineração
(seleção de negativos), descontaminação e composição dos conjuntos."""

import json
import random
import re

import numpy as np
import pytest

from lumi_embed.data import mix as mixmod
from lumi_embed.data.decontaminate import Hasher, is_contaminated, overlap_ratio, render_report
from lumi_embed.data.mine import near_duplicate, select_negatives
from lumi_embed.data.schema import example_id, make_example, validate
from lumi_embed.data.sources import wiki_sections
from lumi_embed.data.synth import build_requests, copies_document, extract_json, looks_portuguese, to_example
from lumi_embed.utils import load_config

WIKI = """Gates é um empresário americano.

William Henry Gates III é um magnata, empresário, diretor executivo, investidor, filantropo e autor americano, que ficou conhecido por fundar, junto com Paul Allen, a Microsoft.

Biografia

Infância e juventude
Gates nasceu em uma família de classe média de Seattle. Seu pai era advogado de grandes empresas, e sua mãe foi professora da Universidade de Washington e diretora de bancos.

Carreira
| tabela | ruim |
Trabalhou na Taito com o desenvolvimento de software básico para máquinas de jogos eletrônicos até seus 16 anos, e depois fundou a Microsoft com Paul Allen."""


def test_schema_ids_and_validation():
    ex = make_example("retrieval", "pt-BR", "inst", "  o que  é? ", "texto  positivo", {"dataset": "x"},
                      negatives=["neg"])
    assert ex["query"] == "o que é?" and ex["negatives"] == [{"text": "neg", "score": None}]
    assert ex["id"] == example_id("retrieval", "o que é?", "texto positivo")
    assert validate(ex) == []
    bad = dict(ex, task="xyz", split="test", query="texto positivo")
    assert len(validate(bad)) == 3


def test_wiki_sections_extracts_lead_and_sections():
    lead, sections = wiki_sections(WIKI)
    assert lead and lead[0].startswith("William Henry Gates III")
    heads = [h for h, _ in sections]
    assert "Infância e juventude" in heads and "Carreira" in heads
    assert all("|" not in p for _, ps in sections for p in ps)


def test_extract_json_tolerates_reasoning_and_noise():
    assert extract_json('analysis blah {"x":1} assistantfinal {"query": "imposto de renda"}', "query")["query"] \
        == "imposto de renda"
    assert extract_json('texto {"query": ""} fim', "query") is None
    assert extract_json("sem json", "query") is None
    assert extract_json('{"parafrase": "a", "contraste": "b"}', "parafrase")["contraste"] == "b"


def test_copy_and_language_filters():
    doc = "As despesas médicas podem ser deduzidas da base de cálculo do imposto de renda devido pelo contribuinte"
    assert copies_document("podem ser deduzidas da base de cálculo do imposto de renda", doc)
    assert not copies_document("quais gastos com saúde abatem o IR?", doc)
    assert looks_portuguese("quais são as regras para dedução de despesas médicas no imposto de renda?")
    assert not looks_portuguese("which medical expenses can be deducted from the income tax base this year?")


@pytest.fixture()
def data_cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    cfg = load_config("base.yaml")
    from lumi_embed.utils import deep_merge

    cfg = deep_merge(cfg, load_config("data.yaml"))
    seeds = [{"id": f"w-{i}", "text": f"A cidade número {i} foi fundada no século XIX. Ela tem uma universidade "
                                       f"antiga e um museu de arte muito visitado por turistas do país inteiro.",
              "source": "wikipedia"} for i in range(60)]
    (tmp_path / "data/embed/seeds").mkdir(parents=True)
    (tmp_path / "data/embed/seeds/seeds.jsonl").write_text("\n".join(json.dumps(s) for s in seeds))
    longs = [{"id": f"wl-{i}", "text": " ".join(["palavra"] * 900) + f" fim {i}.", "source": "wikipedia"}
             for i in range(9)]
    (tmp_path / "data/embed/seeds/long_seeds.jsonl").write_text("\n".join(json.dumps(s) for s in longs))
    for g in cfg["synth"]["generators"].values():
        g.update(n_retrieval=10, n_sts=5, n_long=2)
    return cfg


def test_synth_requests_are_disjoint_across_generators_and_parse(data_cfg):
    keys = list(data_cfg["synth"]["generators"])
    reqs = {k: build_requests(data_cfg, k, i, len(keys), seed=1) for i, k in enumerate(keys)}
    seeds_by_gen = [{r["seed"]["id"] for r in rs} for rs in reqs.values()]
    assert all(not (a & b) for i, a in enumerate(seeds_by_gen) for b in seeds_by_gen[i + 1 :])
    kinds = {r["kind"] for rs in reqs.values() for r in rs}
    assert kinds == {"retrieval", "sts", "long"}
    r = next(x for x in reqs[keys[0]] if x["kind"] == "retrieval")
    assert "Responda apenas em JSON" in r["prompt"] and r["seed"]["text"] in r["prompt"]
    ex = to_example(r, '{"query": "qual universidade antiga existe na cidade?"}', data_cfg, keys[0])
    assert ex and ex["task"] == "retrieval" and ex["source"]["gen_key"] == keys[0] and ex["positive"] == r["seed"]["text"]
    s = next(x for x in reqs[keys[0]] if x["kind"] == "sts")
    ex = to_example(s, '{"parafrase": "Uma frase reescrita com outras palavras para o teste", "contraste": "outra"}',
                    data_cfg, keys[0])
    assert ex["task"] == "sts" and ex["negatives"][0]["kind"] == "contraste"
    lg = next(x for x in reqs[keys[0]] if x["kind"] == "long")
    ex = to_example(lg, '{"query": "o que aparece no fim do texto?"}', data_cfg, keys[0])
    assert ex["source"]["long"] and ex["positive"] == lg["seed"]["text"]


def test_select_negatives_percpos_and_naive():
    cands = [("positivo quase igual", 0.95), ("muito parecido", 0.92), ("bom negativo", 0.70), ("outro", 0.60),
             ("fraco", 0.30)]
    percpos, naive = select_negatives(cands, "positivo quase igual", pos_score=0.9, k=2, perc=0.95)
    assert [n["text"] for n in percpos] == ["bom negativo", "outro"]  # 0,92 ≥ 0,95·0,9 = 0,855 sai
    assert [n["text"] for n in naive] == ["muito parecido", "bom negativo"]
    assert near_duplicate("A casa é azul e grande e bonita.", "a casa é azul e grande e bonita")


def test_decontamination_ngrams_and_exact():
    h = Hasher()
    eval_text = "o supremo tribunal federal julgou a ação direta de inconstitucionalidade proposta pelo partido " \
                "político em março de dois mil e vinte"
    idx = {"ngrams": np.unique(h.ngrams(eval_text, 13, 1)), "texts": np.array([Hasher.text_hash(eval_text)],
                                                                                dtype=np.uint64)}
    assert is_contaminated(h, eval_text.upper(), idx, 13, 0.3) == "exact"
    partial = "segundo a notícia, " + eval_text + " e outras coisas"
    assert overlap_ratio(h, partial, idx["ngrams"], 13) > 0.3
    assert is_contaminated(h, partial, idx, 13, 0.3) == "ngram"
    assert is_contaminated(h, "um texto totalmente diferente sobre culinária baiana e moqueca de peixe", idx, 13,
                           0.3) is None
    # hash estável entre processos (não depende de PYTHONHASHSEED)
    assert Hasher.text_hash("Texto") == Hasher.text_hash("texto")
    md = render_report({"benchmarks": ["mteb_br"], "ngram": 13, "stride": 2, "threshold": 0.3,
                        "eval_index": {"n_texts": 1, "n_ngrams": 5, "tasks": {"X": 1}},
                        "files": {"raw/a.jsonl": {"in": 3, "kept": 2, "dropped": {"ngram": 1}, "negatives_dropped": 0}}})
    assert "| `raw/a.jsonl` | 3 | 2 | 0 | 1 | 0 |" in md


def _mined(i, comp, k=8):
    src = {"retrieval": {"dataset": "wikimedia/wikipedia"}, "synth": {"gen": "g", "corpus": "w"},
           "sts": {"gen": "g"}, "mmarco": {"dataset": "unicamp-dl/mmarco"}, "en": {"dataset": "st/gooaq"},
           "long": {"gen": "g", "long": True}}[comp]
    task = "sts" if comp == "sts" else "retrieval"
    lang = "en" if comp == "en" else "pt-BR"
    ex = make_example(task, lang, "i", f"q {comp} {i}", f"p {comp} {i}", src,
                      negatives=[{"text": f"n{j} {comp} {i}", "score": 0.5} for j in range(k)])
    ex["naive_negatives"] = [{"text": f"nv{j} {comp} {i}", "score": 0.6} for j in range(k)]
    if comp == "mmarco" and i < 5:
        ex.update(r1=True, bm25_negatives=[f"bm{j}" for j in range(70)])
    return ex


def test_mix_builds_disjoint_sets_and_ablations(data_cfg, tmp_path):
    rows = [_mined(i, c) for c in ("retrieval", "synth", "sts", "mmarco", "en", "long") for i in range(120)]
    random.Random(0).shuffle(rows)
    (tmp_path / "data/embed/mined").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data/embed/mined/all.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "data/embed/clean").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data/embed/clean/mmarco_pt.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows if r.get("r1")))
    cfg = data_cfg
    cfg["mix"].update(inputs=["mined/all.jsonl"], dev_per_component=10, dev_long=5)
    cfg["mix"]["s1"]["size"], cfg["mix"]["s2"]["size"] = 200, 100
    cfg["mix"]["long"] = {"replay_s2": 0.0}
    man = mixmod.run_mix(cfg)

    def load(name, split="train"):
        p = tmp_path / f"data/embed/sets/{name}/{split}.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()]

    s1, s2, dev = load("S1"), load("S2"), load("S1", "dev")
    ids1, ids2, idsd = {r["id"] for r in s1}, {r["id"] for r in s2}, {r["id"] for r in dev}
    assert not (ids1 & ids2) and not (ids1 & idsd) and not (ids2 & idsd)
    assert all(len(r["negatives"]) == 1 for r in s1) and all(len(r["negatives"]) == 4 for r in s2)
    assert "labeled_pt" in man["sets"]["S2"]["redistributed_from"]
    naive, nohn = load("S2-naivehn"), load("S2-nohn")
    assert [r["id"] for r in naive] == [r["id"] for r in s2]
    assert all(n["text"].startswith("nv") for r in naive for n in r["negatives"])
    assert all(r["negatives"] == [] for r in nohn)
    real, syn = load("S2-real"), load("S2-syn")
    assert all(mixmod.component(r) in mixmod.REAL for r in real)
    assert all(mixmod.component(r) in mixmod.SYNTH for r in syn)
    assert not ({r["id"] for r in real} & (ids1 | idsd))
    r1 = load("R1")
    assert len(r1) == 5 and all(len(r["negatives"]) == 63 for r in r1)
    longs = load("long")
    assert all(r["source"].get("long") for r in longs)     # sem replay
    assert all(r["task"] == mixmod.LONG_DEV_TASK for r in load("long", "dev"))


def test_mix_only_long_adds_replay_without_touching_other_sets(data_cfg, tmp_path):
    # O estágio longo: só o conjunto long é regravado; S1/S2 continuam idênticos. ~30 % do long é replay
    # curto do S2, sem os exemplos acusados pela auditoria de contaminação.
    rows = [_mined(i, c) for c in ("retrieval", "synth", "sts", "mmarco", "en", "long") for i in range(120)]
    random.Random(0).shuffle(rows)
    (tmp_path / "data/embed/mined").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data/embed/mined/all.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    cfg = data_cfg
    cfg["mix"].update(inputs=["mined/all.jsonl"], dev_per_component=10, dev_long=5)
    cfg["mix"]["s1"]["size"], cfg["mix"]["s2"]["size"] = 200, 100
    mixmod.run_mix(cfg)
    sets = tmp_path / "data/embed/sets"
    before = {n: (sets / n / "train.jsonl").read_text() for n in ("S1", "S2", "S2-real")}
    s2_ids = [json.loads(x)["id"] for x in before["S2"].splitlines()]
    (tmp_path / "results/embed/contamination").mkdir(parents=True)
    (tmp_path / "results/embed/contamination/audit.json").write_text(json.dumps(
        {"sets": {"S2/train": {"hits": [{"id": i, "field": "positive", "tasks": ["Quati"]} for i in s2_ids[:50]]}}}))
    cfg["mix"]["long"] = {"replay_s2": 0.3}
    from lumi_embed.eval import dev as devmod
    assert set(mixmod.DISTRACTOR_CACHES) == {devmod.DISTRACTORS_FILE, devmod.LONG_DISTRACTORS_FILE, "needle/dev.jsonl",
                                             "hard/dev.jsonl"}
    for fname in mixmod.DISTRACTOR_CACHES:  # caches e dev de agulha de um dev anterior
        (sets / fname).parent.mkdir(parents=True, exist_ok=True)
        (sets / fname).write_text('{"task": "x", "text": "y"}\n')
    man = mixmod.run_mix(cfg, only=["long"])
    assert (sets / devmod.DISTRACTORS_FILE).exists() and not (sets / devmod.LONG_DISTRACTORS_FILE).exists()
    assert not (sets / "needle/dev.jsonl").exists()            # sai do dev longo: precisa ser refeito
    assert {n: (sets / n / "train.jsonl").read_text() for n in before} == before
    long_rows = [json.loads(x) for x in (sets / "long/train.jsonl").read_text().splitlines()]
    replay = [r for r in long_rows if not r["source"].get("long")]
    n_long = len(long_rows) - len(replay)
    assert man["sets"]["long"]["replay_s2"] == len(replay) == round(n_long * 0.3 / 0.7)
    assert not {r["id"] for r in replay} & set(s2_ids[:50]) and {r["id"] for r in replay} <= set(s2_ids)
    assert json.loads((sets / "manifest.json").read_text())["sets"]["S2-real"]["train"] > 0


class _WordTok:
    """Tokenizer de mentira: um token por palavra ou quebra de linha (decodificar e codificar de novo dá o mesmo)."""

    def encode(self, text, add_special_tokens=False):
        return re.findall(r"\n|[^\s]+", text)

    def decode(self, ids):
        out = ""
        for t in ids:
            out += t if t == "\n" else (" " if out and not out.endswith("\n") else "") + t
        return out


def test_needle_dev_hides_dev_positives_in_shared_long_backgrounds(monkeypatch):
    # Dev de agulha: cada positivo de retrieval em PT do dev curto entra num fundo feito de documentos do dev
    # longo; os documentos do mesmo comprimento dividem os fundos, e o fundo sem agulha é o negativo.
    from lumi_embed.data import needle as nd

    monkeypatch.setattr(nd, "LENGTHS", {"needle_2k": 200, "needle_4k": 400, "needle_8k": 800})
    s2 = [{"id": f"r{i}", "task": "retrieval", "query": f"pergunta {i}", "instruction": "Dada uma pergunta",
           "positive": " ".join([f"agulha{i}"] * 45) + ".", "source": {"dataset": "wikipedia_pt"}} for i in range(12)]
    s2 += [{"id": "en", "task": "retrieval", "lang": "en", "query": "q", "positive": "x " * 60,
            "source": {"dataset": "gooaq"}},
           {"id": "sts", "task": "sts", "query": "q", "positive": "y " * 60, "source": {"gen": "g"}},
           {"id": "curto", "task": "retrieval", "query": "q", "positive": "curto.", "source": {"dataset": "wikipedia_pt"}}]
    long_dev = [{"positive": " ".join(f"fundo{k}p{i}." if i % 12 == 11 else f"fundo{k}p{i}" for i in range(300))}
                for k in range(9)]
    tok = _WordTok()
    rows = nd.build_needle_dev(tok, s2, long_dev, n_needles=12, n_backgrounds=3)
    assert len(rows) == 36 and {r["task"] for r in rows} == set(nd.LENGTHS)
    needle = {r["id"]: r["positive"] for r in s2}
    for r in rows:
        length = nd.LENGTHS[r["task"]]
        assert needle[r["source"]["needle_of"]] in r["positive"] and r["instruction"] == "Dada uma pergunta"
        assert len(tok.encode(r["positive"])) <= length - nd.MARGIN
        bare = r["negatives"][0]["text"]
        assert "agulha" not in bare and len(tok.encode(bare)) <= length - nd.MARGIN
        assert r["source"]["depth"] == 0 or bare.split()[0] == r["positive"].split()[0]   # o mesmo fundo
    assert {r["source"]["needle_of"] for r in rows} == {f"r{i}" for i in range(12)}     # sem en, sts e curtos
    per_bg: dict = {}
    for r in rows:
        per_bg.setdefault((r["task"], r["source"]["background"]), []).append(r)
    assert sorted(len(v) for v in per_bg.values()) == [4] * 9                         # 12 agulhas, 3 fundos
    depth: dict = {}
    for r in rows:
        depth.setdefault(r["source"]["needle_of"], []).append(r["source"]["depth"])
    assert all(max(d) - min(d) <= 0.1 for d in depth.values())                        # mesma profundidade
    assert nd.build_needle_dev(tok, s2, long_dev, n_needles=12, n_backgrounds=3) == rows   # determinístico
    with pytest.raises(Exception, match="agulhas possíveis"):
        nd.build_needle_dev(tok, s2, long_dev, n_needles=13, n_backgrounds=3)
    with pytest.raises(Exception, match="não bastam"):
        nd.build_needle_dev(tok, s2, long_dev, n_needles=12, n_backgrounds=4)


def test_anint_windows_selection_and_stages(tmp_path, monkeypatch):
    # AnInter: janela circular do paper (cada resposta em k + 1 emendas por nível), pares inéditos primeiro,
    # sem contaminação nem acusados pela auditoria, e replay curto do S2 na proporção pedida.
    from lumi_embed.data import anint as an

    w = an.windows(10, [1, 2, 3], seed=0)
    assert all(len(x) == 2 + 3 + 4 for x in w) and all(g in win for g, ws in enumerate(w) for win in ws)
    assert an.windows(10, [1, 2, 3], seed=0) == w
    monkeypatch.setattr(an, "audit_hit_ids", lambda: {"m3"})

    def ex(i, gap=0.3, words=150, ds="wikipedia_pt", rank=1, task="retrieval"):
        return {"id": f"m{i}", "task": task, "query": f"q{i}", "positive": " ".join([f"p{i}"] * words),
                "pos_score": 0.8, "naive_negatives": [{"text": f"n{i}", "score": round(0.8 - gap, 4)}],
                "negatives": [{"text": f"n{i}", "score": round(0.8 - gap, 4)}], "teacher": {"rank_pos": rank},
                "source": {"dataset": ds}}

    acfg = {"components": ["natural", "mmarco"], "words": [100, 250], "min_gap": 0.15, "n_queries": 6,
            "negatives": 1, "replay_s2": 0.5, "stages": {"anint-a": [1, 2], "anint-b": [3]}}
    cands = [ex(i) for i in range(6)] + [ex(6, ds="mmarco_pt"), ex(7)]
    rejected = [ex(20, gap=0.05), ex(21, words=50), ex(22, rank=2), ex(23, ds="gooaq"), ex(24, task="sts")]
    assert all(an.eligible(c, acfg) for c in cands) and not any(an.eligible(c, acfg) for c in rejected)
    s2 = [{"id": f"s{i}", "task": "sts", "query": f"a{i}", "positive": f"b{i}", "negatives": []} for i in range(10)]
    seen = {"m0", "m1"}
    golds, sets, info = an.build_anint(cands, s2, acfg, seen, lambda t: t == "q5", seed=0)
    assert info["selection"] == {"fresh": 4, "seen": 2, "skipped_audit_or_duplicate": 1, "skipped_contaminated": 1}
    assert {g.split()[0] for g in golds[:4]} == {"p2", "p4", "p6", "p7"}            # inéditos primeiro
    assert {g.split()[0] for g in golds[4:]} == {"p0", "p1"}
    for stage, per_query in (("anint-a", 2 + 3), ("anint-b", 4)):
        rows = sets[stage]
        mine = [r for r in rows if "gold" in r]
        assert len(mine) == 6 and len(rows) - len(mine) == 6                         # replay: 50 %
        for r in mine:
            assert golds[r["gold"]] == r["positive"] and len(r["windows"]) == per_query
            assert all(r["gold"] in win for win in r["windows"]) and len(r["negatives"]) == 1
            assert r["source"]["fresh"] == (r["source"]["of"] not in seen)
    assert info["stages"]["anint-b"]["windows_per_query"] == 4 and info["replay_s2"] == 6
    with pytest.raises(Exception, match="insuficientes"):
        an.build_anint([], s2, acfg, seen, lambda t: False, seed=0)

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    for name, ids in (("S2/train", ["a", "b"]), ("long/dev", ["c"]), ("anint-a/train", ["z"]), ("needle/dev", ["y"])):
        f = tmp_path / "data/embed/sets" / f"{name}.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(json.dumps({"id": i}) + "\n" for i in ids))
    assert an.seen_ids() == {"a", "b", "c"}                                          # sem os derivados
    assert an.dev_ids() == {"c", "y"}                     # nunca entram no treino, nem como "já vistos"


def test_hard_dev_uses_untrained_pairs_the_teacher_finds_close(tmp_path, monkeypatch):
    # Dev difícil: só pares fora de qualquer treino (no AnInter, pelo id de origem), com o positivo em 1º no
    # teacher e pouca folga. Os concorrentes são os vizinhos minerados; textos contaminados ficam de fora.
    from lumi_embed.data import harddev as hd

    def ex(i, gap=0.05, ds="wikipedia_pt", rank=1, task="retrieval"):
        return {"id": f"m{i}", "task": task, "query": f"q{i}", "positive": f"p{i}", "pos_score": 0.8, "instruction": "I",
                "naive_negatives": [{"text": f"n{i}", "score": round(0.8 - gap, 4)}],
                "negatives": [{"text": f"n{i}", "score": 0.7}, {"text": f"k{i}", "score": 0.6}],
                "teacher": {"rank_pos": rank}, "source": {"dataset": ds}}

    mined = [ex(i) for i in range(6)] + [ex(6, ds="mmarco_pt")]
    mined += [ex(20, gap=0.3), ex(21, rank=2), ex(22, ds="gooaq"), ex(23, task="sts")]
    rows = hd.build_hard_dev(mined, {"m0"}, {"p1"}, lambda t: t == "k2", n=2, max_gap=0.1)
    assert {r["task"] for r in rows} == {"hard_wiki", "hard_mmarco"} and len(rows) == 3
    assert {r["id"] for r in rows} <= {"m3", "m4", "m5", "m6"}
    assert all([x["text"] for x in r["negatives"]] == [f"n{r['id'][1:]}", f"k{r['id'][1:]}"] for r in rows)

    monkeypatch.setenv("LUMI_WORKDIR", str(tmp_path))
    files = {"S2/train": [{"id": "a"}], "S2/dev": [{"id": "m1"}, {"id": "m2"}],
             "needle/dev": [{"id": "needle_2k-m1", "source": {"needle_of": "m1"}}],
             "anint-a/train": [{"id": "anint-m1", "gold": 0, "source": {"of": "m1"}}, {"id": "s9", "source": {}}]}
    for name, rs in files.items():
        f = tmp_path / "data/embed/sets" / f"{name}.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(json.dumps(r) + "\n" for r in rs))
    assert hd.trained_ids() == {"a", "m1", "s9"}
    assert hd.anint_overlap() == {"pares_do_aninter": 1, "S2/dev": 2, "S2/dev no AnInter": 1,
                                  "needle/dev": 1, "needle/dev no AnInter": 1}


def test_mmarco_samples_only_queries_with_triples(data_cfg, tmp_path, monkeypatch):
    # Regressão: as queries eram sorteadas entre todas as de treino, mas só as que estão nos trios
    # oficiais têm positivo; metade das escolhidas sumia.
    from lumi_embed.data import sources

    d = tmp_path / "mm"
    d.mkdir()
    (d / "q.tsv").write_text("".join(f"{i}\tpergunta número {i}?\n" for i in range(20)))
    (d / "t.tsv").write_text("".join(f"{i}\t{100 + i}\t{200 + i * 10 + k}\n" for i in range(0, 20, 2) for k in range(5)))
    pids = [100 + i for i in range(0, 20, 2)] + [200 + i * 10 + k for i in range(0, 20, 2) for k in range(5)]
    (d / "c.tsv").write_text("".join(f"{p}\tpassagem {p} sobre o assunto.\n" for p in pids))
    files = {"Q": d / "q.tsv", "T": d / "t.tsv", "C": d / "c.tsv"}
    monkeypatch.setattr(sources, "download", lambda repo, rev, path: str(files[path]))
    data_cfg["sources"]["mmarco"].update(queries="Q", triples="T", collection="C", n_queries=6, r1_queries=2,
                                         r1_negatives=4, other_negatives=1)
    stats = sources.mmarco_pt(data_cfg, seed=1)
    assert stats == {"mmarco_pt": 6, "r1_queries": 2}
    rows = [json.loads(x) for x in (tmp_path / "data/embed/raw/mmarco_pt.jsonl").read_text().splitlines()]
    assert all(int(r["source"]["qid"]) % 2 == 0 for r in rows)
    assert sorted(len(r["bm25_negatives"]) for r in rows) == [1, 1, 1, 1, 4, 4]


def test_run_synth_end_to_end_with_fake_vllm(data_cfg, tmp_path, monkeypatch):
    # O laço completo da síntese (geração em lotes, filtros, gravação, retomada) com um vLLM falso.
    # Regressão: a pasta data/embed/synth/ não existia e o primeiro lote se perdia ao gravar.
    import sys
    import types

    calls = {"llm": 0, "convs": 0}

    class FakeLLM:
        def __init__(self, **kwargs):
            calls["llm"] += 1

        def chat(self, convs, sp, use_tqdm=False, chat_template_kwargs=None):
            calls["convs"] += len(convs)
            outs = []
            for conv in convs:
                prompt = conv[-1]["content"]
                if prompt.startswith("Reescreva a frase"):
                    text = ('{"parafrase": "Uma frase reescrita com outras palavras para o teste", '
                            '"contraste": "Uma frase parecida com sentido diferente"}')
                else:
                    text = 'assistantfinal{"query": "qual universidade antiga existe na cidade?"}'
                outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text)]))
            return outs

    fake = types.ModuleType("vllm")
    fake.LLM = FakeLLM
    fake.SamplingParams = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "vllm", fake)
    from lumi_embed.data.synth import run_synth

    data_cfg["synth"]["chunk"] = 7
    key = list(data_cfg["synth"]["generators"])[0]
    assert not (tmp_path / "data/embed/synth").exists()
    res = run_synth(data_cfg, key)
    rows = [json.loads(x) for x in (tmp_path / "data/embed/synth" / f"{key}.jsonl").read_text().splitlines()]
    assert res["new"] == len(rows) == calls["convs"] > 7  # mais de um lote, nada rejeitado
    assert {r["task"] for r in rows} == {"retrieval", "sts"} and any(r["source"].get("long") for r in rows)
    # retomada: tudo já feito, o modelo nem é carregado de novo
    res2 = run_synth(data_cfg, key)
    assert res2["new"] == 0 and calls["llm"] == 1


def test_run_mine_end_to_end_with_fake_teacher(data_cfg, tmp_path, monkeypatch):
    # O laço completo da mineração com um "teacher" falso (saco de palavras com hash), na CPU.
    pytest.importorskip("torch")
    import hashlib
    import sys
    import types

    def bow(text: str, dim: int = 128) -> list[float]:
        v = [0.0] * dim
        for w in text.lower().replace("?", " ").replace(".", " ").split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
        return v

    engines = []

    class FakeLLM:
        def __init__(self, **kwargs):
            assert kwargs.get("runner") == "pooling"
            engines.append(1)

        def embed(self, texts, use_tqdm=False, tokenization_kwargs=None):
            assert tokenization_kwargs["truncation"] is True
            return [types.SimpleNamespace(outputs=types.SimpleNamespace(embedding=bow(t))) for t in texts]

    fake = types.ModuleType("vllm")
    fake.LLM = FakeLLM
    monkeypatch.setitem(sys.modules, "vllm", fake)
    from lumi_embed.data.mine import run_mine

    rows = []
    for i in range(24):
        rows.append(make_example("retrieval", "pt-BR", "inst", f"quando a cidade{i} foi fundada?",
                                 f"A cidade{i} foi fundada no século XIX e tem um museu de arte.", {"dataset": "x"}))
    for i in range(3):
        rows.append(make_example("retrieval", "pt-BR", "inst", f"o que diz o trecho {i} do documento?",
                                 f"documento longo {i} " + "palavra " * 50, {"gen": "g", "long": True}))
    for i in range(6):
        rows.append(make_example("sts", "pt-BR", "inst", f"o rio{i} corta a cidade de norte a sul",
                                 f"a cidade é atravessada pelo rio{i} de norte a sul", {"gen": "g"},
                                 negatives=[{"text": f"o rio{i} corta a cidade de leste a oeste", "kind": "contraste"}]))
    clean = tmp_path / "data/embed/clean"
    clean.mkdir(parents=True)
    (clean / "a.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    data_cfg["mining"].update(inputs=["clean/a.jsonl"], embed_chunk=10, synthetic_min_cos=0.0, positive_rank_check=64,
                              defer_families=[], long_backend="vllm")

    stats = run_mine(data_cfg)
    assert set(stats) == {"retrieval", "retrieval_long", "sts"}
    for fam, st in stats.items():
        assert st["in"] == st["out"] + st["drop_low_cos"] + st["drop_rank"], fam
        out = [json.loads(x) for x in (tmp_path / "data/embed/mined" / f"{fam}.jsonl").read_text().splitlines()]
        assert len(out) == st["out"]
        for r in out:
            assert r["positive"] not in {n["text"] for n in r["negatives"]}
            assert isinstance(r["pos_score"], float) and r["teacher"]["rank_pos"] >= 1
    sts = [json.loads(x) for x in (tmp_path / "data/embed/mined/sts.jsonl").read_text().splitlines()]
    assert all(r["negatives"][0]["kind"] == "contraste" for r in sts)
    ret = [json.loads(x) for x in (tmp_path / "data/embed/mined/retrieval.jsonl").read_text().splitlines()]
    assert sum(len(r["negatives"]) for r in ret) > 0  # outras cidades viram negativos
    assert (tmp_path / "data/embed/mined/stats.json").exists()
    # retomada: famílias prontas (arquivo + stats_<família>.json) não são refeitas nem carregam o teacher
    assert all((tmp_path / f"data/embed/mined/stats_{fam}.json").exists() for fam in stats)
    (tmp_path / "data/embed/mined/stats_sts.json").unlink()   # simula um job que morreu antes do sts
    stats2 = run_mine(data_cfg)
    assert stats2 == stats and len(engines) == 2               # só o sts foi refeito
    # família adiada: não é minerada nem gera arquivo, e o resto continua pulado
    (tmp_path / "data/embed/mined/stats_retrieval_long.json").unlink()
    (tmp_path / "data/embed/mined/retrieval_long.jsonl").unlink()
    data_cfg["mining"]["defer_families"] = ["retrieval_long"]
    stats3 = run_mine(data_cfg)
    assert stats3["retrieval_long"] == {"in": 3, "deferred": True} and len(engines) == 2
    assert not (tmp_path / "data/embed/mined/retrieval_long.jsonl").exists()


def test_spun_text_filter():
    # Texto "spinado" da web (troca automática de "o" por "este", inclusive no fim de palavras)
    from lumi_embed.data.decontaminate import is_spun

    assert is_spun("Vejam a situaçãeste do Estado do Rio, recordista em terceirizações.")
    assert is_spun("Com a plateia lotada de modo a assistir à sua atuaçãeste, Myrthes surpreendeu este juiz")
    for ok in ("A mãe e as irmãs estão nesta situação.", "Os alemães e os cães, este e aquele.",
               "As lições desta questão são essas.", "Irmã, esta é a capital."):
        assert not is_spun(ok), ok


def test_run_decontaminate_drops_spun_examples_and_negatives(data_cfg, tmp_path, monkeypatch):
    from lumi_embed.data import decontaminate as dc

    empty = {"ngrams": np.array([], dtype=np.uint64), "texts": np.array([], dtype=np.uint64),
             "meta": {"n_texts": 0, "n_ngrams": 0, "tasks": {}}}
    monkeypatch.setattr(dc, "build_index", lambda cfg: dict(empty))
    rows = [
        make_example("retrieval", "pt-BR", "i", "qual a situação do estado?", "Vejam a situaçãeste do Estado.", {"dataset": "x"}),
        make_example("retrieval", "pt-BR", "i", "qual a capital do Brasil?", "Brasília é a capital do Brasil.",
                     {"dataset": "x"}, negatives=["Com a sua atuaçãeste, ele venceu.", "Rio de Janeiro foi capital."]),
    ]
    raw = tmp_path / "data/embed/raw"
    raw.mkdir(parents=True)
    (raw / "t.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    data_cfg["decontamination"]["inputs"] = ["raw/t.jsonl"]
    rep = dc.run_decontaminate(data_cfg)
    s = rep["files"]["raw/t.jsonl"]
    assert s == {"in": 2, "kept": 1, "dropped": {"spun": 1}, "negatives_dropped": 1}
    kept = [json.loads(x) for x in (tmp_path / "data/embed/clean/t.jsonl").read_text().splitlines()]
    assert [n["text"] for n in kept[0]["negatives"]] == ["Rio de Janeiro foi capital."]
    assert "spinado" in (tmp_path / "results/embed/contamination/report.md").read_text()


def test_eval_index_is_saved_per_task_and_resumes(data_cfg, tmp_path, monkeypatch):
    # O índice de avaliação é salvo tarefa a tarefa: um job que morre no meio continua de onde parou.
    import types

    from lumi_embed.data import decontaminate as dc

    loads = []

    def task(name, texts):
        t = types.SimpleNamespace(metadata=types.SimpleNamespace(name=name), dataset=None)

        def load_data():
            loads.append(name)
            t.dataset = {"test": {"corpus": texts}}

        t.load_data = load_data
        return t

    long_txt = " ".join(f"palavra{i}" for i in range(40))
    tasks = [task("A", [long_txt, "curto"]), task("B", [long_txt + " extra"]), task("Grande", [long_txt + " x"])]
    monkeypatch.setattr(dc, "eval_tasks", lambda benchmarks: tasks)
    data_cfg["decontamination"]["skip_tasks"] = ["Grande"]
    idx = dc.build_index(data_cfg)
    assert loads == ["A", "B"] and idx["meta"]["tasks"]["Grande"].startswith("excluída")
    assert idx["meta"]["tasks"]["A"] == 1 and len(idx["texts"]) == 2 and len(idx["ngrams"]) > 0
    # simula um job que morreu depois de indexar A e B: o índice final some, as tarefas ficam
    (tmp_path / "data/embed/decontam/eval_index.npz").unlink()
    loads.clear()
    idx2 = dc.build_index(data_cfg)
    assert loads == [] and (idx2["ngrams"] == idx["ngrams"]).all()


def test_eval_index_from_before_version_2_is_rebuilt(data_cfg, tmp_path, monkeypatch):
    # Um índice gravado antes da correção do extrator (chave sem index_version) não pode ser reaproveitado.
    from lumi_embed.data import decontaminate as dc

    d = tmp_path / "data/embed/decontam"
    d.mkdir(parents=True)
    dc_cfg = data_cfg["decontamination"]
    np.savez(d / "eval_index.npz", ngrams=np.array([1, 2], dtype=np.uint64), texts=np.array([3], dtype=np.uint64))
    (d / "eval_index.json").write_text(json.dumps({"key": {k: dc_cfg[k] for k in ("benchmarks", "ngram", "stride")},
                                                   "tasks": {}, "n_ngrams": 2, "n_texts": 1}))
    called = []
    monkeypatch.setattr(dc, "eval_tasks", lambda b: called.append(b) or [])
    dc_cfg["skip_tasks"] = []
    dc.build_index(data_cfg)
    assert called, "o índice antigo devia ser refeito"


def _legacy_task(name, corpus, queries, loads=None):
    # Formato antigo do mteb (retrieval do mteb_pt, LongEmbed): textos em task.corpus / task.queries.
    import types

    t = types.SimpleNamespace(metadata=types.SimpleNamespace(name=name), dataset=None)

    def load_data():
        if loads is not None:
            loads.append(name)
        t.corpus = {"test": {f"d{i}": {"title": "", "text": c} for i, c in enumerate(corpus)}}
        t.queries = {"test": {f"q{i}": q for i, q in enumerate(queries)}}
        t.relevant_docs = {"test": {"q0": {"d0": 1}}}

    t.load_data = load_data
    return t


def test_eval_index_reads_legacy_corpus_and_queries(data_cfg, tmp_path, monkeypatch):
    # Regressão: as tarefas de retrieval do MTEB-BR entravam com 0 textos (só task.dataset era lido).
    from lumi_embed.data import decontaminate as dc

    doc = " ".join(f"documento{i}" for i in range(40))
    query = "qual é a regra para declarar despesas médicas no imposto de renda deste ano"
    monkeypatch.setattr(dc, "eval_tasks", lambda b: [_legacy_task("FaqBacenRetrieval", [doc], [query])])
    idx = dc.build_index(data_cfg)
    assert idx["meta"]["tasks"]["FaqBacenRetrieval"] == 2
    h = dc.Hasher()
    assert dc.is_contaminated(h, doc, idx, 13, 0.3) == "exact"
    assert dc.is_contaminated(h, query, idx, 13, 0.3) == "exact"


def test_eval_index_fails_on_task_without_texts(data_cfg, monkeypatch):
    from lumi_embed.data import decontaminate as dc
    from lumi_embed.utils import EmbedError

    monkeypatch.setattr(dc, "eval_tasks", lambda b: [_legacy_task("Vazia", [], [])])
    with pytest.raises(EmbedError, match="sem nenhum texto"):
        dc.build_index(data_cfg)


def test_audit_redoes_empty_cached_tasks_and_finds_hits(data_cfg, tmp_path, monkeypatch):
    # Cache com a tarefa vazia (extrator antigo) é refeito; a auditoria acha o texto e atribui à tarefa.
    from lumi_embed.data import decontaminate as dc

    n, stride = data_cfg["decontamination"]["ngram"], data_cfg["decontamination"]["stride"]
    task_dir = tmp_path / f"data/embed/decontam/tasks_n{n}_s{stride}"
    task_dir.mkdir(parents=True)
    empty = np.array([], dtype=np.uint64)
    np.savez(task_dir / "Quati.npz", texts=empty, ngrams=empty, count=np.array(0))
    doc = " ".join(f"passagem{i}" for i in range(40))
    loads = []
    monkeypatch.setattr(dc, "eval_tasks", lambda b: [_legacy_task("Quati", [doc], ["pergunta curta demais"], loads)])
    sets = tmp_path / "data/embed/sets/S1"
    sets.mkdir(parents=True)
    rows = [{"id": "a", "query": "consulta qualquer sobre a passagem", "positive": doc, "negatives": []},
            {"id": "b", "query": "outra consulta", "positive": "texto limpo sem relação nenhuma com a avaliação",
             "negatives": [{"text": doc, "score": 0.5}]},
            {"id": "c", "query": "nada", "positive": "também limpo", "negatives": []}]
    (sets / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    # relatório do filtro original: a tarefa tinha 0 textos no índice usado para filtrar
    (tmp_path / "results/embed/contamination").mkdir(parents=True)
    (tmp_path / "results/embed/contamination/report.json").write_text(
        json.dumps({"eval_index": {"tasks": {"Quati": 0, "Outra": 10}}}))
    rep = dc.run_audit(data_cfg)
    assert loads == ["Quati"] and rep["focus_tasks"] == ["Quati"]
    s = rep["sets"]["S1/train"]
    assert s["examples"] == 3 and s["examples_hit"] == 2
    assert s["by_field"] == {"positive": 1, "negative": 1} and s["by_task"] == {"Quati": 2}
    assert s["examples_by_task"] == {"Quati": 2} and {h["id"] for h in s["hits"]} == {"a", "b"}
    assert "Quati: 2" in (tmp_path / "results/embed/contamination/audit.md").read_text()
    # job reiniciado: os caches já estão refeitos, e a lista de tarefas continua a mesma
    (tmp_path / "data/embed/decontam/eval_index.npz").unlink()
    loads.clear()
    assert dc.run_audit(data_cfg)["focus_tasks"] == ["Quati"] and loads == []


def test_cached_near_dup_matches_reference_and_selection_is_unchanged():
    # A versão com cache e parada antecipada tem de dar exatamente o mesmo resultado da original.
    from lumi_embed.data.mine import NearDup

    rng = random.Random(0)
    vocab = [f"p{i}" for i in range(30)]
    base = [" ".join(rng.choice(vocab) for _ in range(rng.randint(2, 60))) for _ in range(40)]
    variants = []
    for b in base:
        w = b.split()
        for _ in range(3):
            v = list(w)
            for _ in range(rng.randint(0, 4)):
                if v:
                    v[rng.randrange(len(v))] = rng.choice(vocab)
            variants.append(" ".join(v) + rng.choice(["", ".", "!"]))
    texts = base + variants + ["A casa é azul.", "a casa É azul", "", "um dois"]
    dup = NearDup()
    for a in texts[::3]:
        for b in texts[::5]:
            assert dup(a, b) == near_duplicate(a, b), (a, b)
    for _ in range(50):
        pos = rng.choice(texts)
        cands = sorted(((rng.choice(texts), rng.random()) for _ in range(20)), key=lambda x: -x[1])
        ps = rng.random()
        ref_clean = [(t, s) for t, s in cands if not near_duplicate(t, pos)]
        ref_perc = [{"text": t, "score": round(s, 4)} for t, s in ref_clean if s < 0.95 * ps][:4]
        ref_naive = [{"text": t, "score": round(s, 4)} for t, s in ref_clean][:4]
        assert select_negatives(cands, pos, ps, 4, 0.95, dup=dup) == (ref_perc, ref_naive)
        assert select_negatives(cands, pos, ps, 4, 0.95) == (ref_perc, ref_naive)


def test_exit_now_flushes_logs_and_output(tmp_path):
    # Etapas com vLLM saem por os._exit (a desmontagem do motor aborta): nada pode se perder.
    import os
    import subprocess
    import sys
    from pathlib import Path

    src = str(Path(__file__).resolve().parents[1] / "src")
    code = ("import logging, sys; from lumi_embed.cli import _exit_now; from lumi_embed.utils import setup_logging; "
            "from pathlib import Path; setup_logging(Path(sys.argv[1])); "
            "logging.getLogger('lumi_embed.t').info('gravado no log'); "
            "print('saida padrao'); _exit_now(0)")
    log = tmp_path / "x.log"
    r = subprocess.run([sys.executable, "-c", code, str(log)], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": src})
    assert r.returncode == 0, r.stderr
    assert "saida padrao" in r.stdout and "gravado no log" in log.read_text()


def test_decontam_keeps_report_of_previous_index_version(data_cfg, tmp_path, monkeypatch):
    # Refazer o filtro com o índice corrigido não apaga o relatório do filtro original (v1).
    from lumi_embed.data import decontaminate as dc

    d = tmp_path / "results/embed/contamination"
    d.mkdir(parents=True)
    (d / "report.json").write_text(json.dumps({"eval_index": {"key": {"ngram": 13}, "tasks": {"Quati": 0}}}))
    (d / "report.md").write_text("filtro original")
    empty = {"ngrams": np.array([], dtype=np.uint64), "texts": np.array([], dtype=np.uint64),
             "meta": {"n_texts": 0, "n_ngrams": 0, "tasks": {}, "key": {"index_version": dc.INDEX_VERSION}}}
    monkeypatch.setattr(dc, "build_index", lambda cfg: empty)
    data_cfg["decontamination"]["inputs"] = []
    dc.run_decontaminate(data_cfg)
    assert (d / "report_index_v1.md").read_text() == "filtro original"
    assert json.loads((d / "report_index_v1.json").read_text())["eval_index"]["tasks"] == {"Quati": 0}
    assert (d / "report.json").exists()


def test_long_family_uses_transformers_teacher(data_cfg, tmp_path, monkeypatch):
    # long_backend: hf — a família longa vai pelo teacher do transformers; as outras continuam no vLLM.
    pytest.importorskip("torch")
    import sys
    import types

    import torch

    from lumi_embed.data import mine

    def vec(texts):
        return torch.nn.functional.normalize(torch.stack([torch.tensor([float(len(t) % 7 + 1), 1.0, float(i % 3)])
                                                          for i, t in enumerate(texts)]), dim=-1)

    calls = {"vllm": 0, "hf": []}

    class FakeLLM:
        def __init__(self, **kw):
            calls["vllm"] += 1

        def embed(self, texts, use_tqdm=False, tokenization_kwargs=None):
            return [types.SimpleNamespace(outputs=types.SimpleNamespace(embedding=v.tolist())) for v in vec(texts)]

    class FakeHF:
        def __init__(self, mcfg, max_len):
            self.cfg, self.max_len = mcfg, max_len
            calls["hf"].append(max_len)

        def embed(self, texts):
            return vec(texts)

        query_text = mine.Teacher.query_text

    fake = types.ModuleType("vllm")
    fake.LLM = FakeLLM
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setattr(mine, "HFTeacher", FakeHF)
    rows = [make_example("retrieval", "pt-BR", "inst", f"pergunta {i}", f"documento longo {i} " + "x " * 40,
                         {"gen": "g", "long": True}) for i in range(4)]
    rows += [make_example("retrieval", "pt-BR", "inst", f"q{i}", f"passagem {i}", {"dataset": "x"}) for i in range(4)]
    clean = tmp_path / "data/embed/clean"
    clean.mkdir(parents=True)
    (clean / "a.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    data_cfg["mining"].update(inputs=["clean/a.jsonl"], synthetic_min_cos=-1.0, positive_rank_check=64,
                              defer_families=[], long_backend="hf")
    stats = mine.run_mine(data_cfg)
    assert stats["retrieval_long"]["backend"] == "transformers" and stats["retrieval"]["backend"] == "vllm"
    assert calls["hf"] == [int(data_cfg["mining"]["max_len_long"])] and calls["vllm"] == 1


def test_hf_teacher_left_padding_last_token_is_batch_invariant(tmp_path, tiny_tok_dir):
    # O teacher do transformers (padding à esquerda, último token) dá o mesmo vetor sozinho ou em lote.
    torch = pytest.importorskip("torch")
    from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

    from lumi_embed.data.mine import HFTeacher

    tok = AutoTokenizer.from_pretrained(str(tiny_tok_dir))
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, intermediate_size=128, pad_token_id=0)
    torch.manual_seed(0)
    Qwen3Model(cfg).save_pretrained(tmp_path / "q")
    tok.save_pretrained(tmp_path / "q")
    t = HFTeacher({"model": str(tmp_path / "q"), "hf_batch_long": 3}, max_len=64)
    texts = ["a cidade foi fundada no século XIX e tem um museu", "rio", "o governo construiu uma ferrovia longa até o porto",
             "museu de arte"]
    batched = t.embed(texts)
    alone = torch.cat([t.embed([x]) for x in texts])
    assert torch.nn.functional.cosine_similarity(batched, alone).min() >= 0.9999
    assert torch.allclose(batched.norm(dim=-1), torch.ones(len(texts)), atol=1e-5)


def test_long_family_cosine_threshold_is_separate(data_cfg):
    # Na família longa, a pergunta sobre um trecho tem cosseno baixo com o documento inteiro: o limiar
    # de cosseno dela é próprio (synthetic_min_cos_long); o filtro de posição continua valendo.
    torch = pytest.importorskip("torch")
    from lumi_embed.data.mine import mine_group

    class T:
        def __init__(self, max_len):
            self.max_len, self.cfg = max_len, data_cfg["mining"]

        def query_text(self, ex):
            return ex["query"]

        def embed(self, texts):  # query e documento com cosseno 0,5; outro documento ortogonal
            table = {"q": [1.0, 0.0], "doc": [0.5, 0.8660254], "outro": [0.0, 1.0]}
            return torch.tensor([table[t] for t in texts])

    rows = [make_example("retrieval", "pt-BR", "inst", "q", "doc", {"gen": "g", "long": True})]
    rows[0]["query"], rows[0]["positive"] = "q", "doc"
    mcfg = {**data_cfg["mining"], "synthetic_min_cos": 0.7, "synthetic_min_cos_long": 0.0, "positive_rank_check": 10}
    kept, st = mine_group(T(int(mcfg["max_len_long"])), rows, ["outro"], mcfg)
    assert len(kept) == 1 and st["drop_low_cos"] == 0
    kept, st = mine_group(T(int(mcfg["max_len"])), rows, ["outro"], mcfg)   # família curta: 0,7 vale
    assert len(kept) == 0 and st["drop_low_cos"] == 1
