import random
import re
import unicodedata
from dataclasses import dataclass, field
from datasets import load_dataset

DATA_RATIO = {
    "en": 0.6,
    "zh": 0.3,
    "code": 0.1,
}

DATASET_SOURCES = {
    "en": [
        "HuggingFaceFW/fineweb", 
        "allenai/c4",
        "allenai/dolma",
        "monology/pile-uncopyrighted",
        "togethercomputer/RedPajama-Data-V2",
        "openbmb/Ultra-FineWeb:en",
    ],
    "zh": [
        "BAAI/IndustryCorpus2",
        "Skywork/SkyPile-150B",
        "CASIA-LM/ChineseWebText2.0", 
        "Tele-AI/TeleChat-PTD",  
        "BAAI/CCI3-Data", 
        "openbmb/Ultra-FineWeb:zh"
    ],
    "code": [
        "bigcode/the-stack-v2-train"
    ]
}

def sample_mixed_dataset(pools: dict, total_samples: int, ratio: dict = DATA_RATIO):
    mixed = []
    for domain, frac in ratio.items():
        pool = pools.get(domain, [])
        n = int(total_samples * frac)
        if len(pool) < n:
            # 数据池不够时循环采样(演示用,生产中应报警或做上采样策略)
            picked = [random.choice(pool) for _ in range(n)] if pool else []
        else:
            picked = random.sample(pool, n)
        mixed.extend([{"domain": domain, "text": t} for t in picked])
    random.shuffle(mixed)
    return mixed


def normalize_text(text: str) -> str:
    # 去除变音符号
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))

    # 合并多余空格(不影响 \n \t \r 本身,只清理空格连续出现的情况)
    text = re.sub(r"[ ]{2,}", " ", text)
    # 合并多余空行(3个及以上换行 -> 2个)
    text = re.sub(r"\n{3,}", "\n\n", text)

    text = text.lower()
    return text.strip()


@dataclass
class DataFilter:
    model_path: str = None
    threshold: float = 0.5 
    positive_label: str = "__label__1"
    _model: object = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.model_path:
            try:
                import fasttext
                self._model = fasttext.load_model(self.model_path)
            except Exception as e:
                print(f"未能加载fastText 模型({e})")
                self._model = None

    def _fallback_score(self, text: str) -> float:
        length_score = min(len(text) / 500, 1.0)
        return round(0.3 + 0.6 * length_score, 4)

    def score(self, text: str) -> float:
        norm_text = normalize_text(text)
        if self._model is not None:
            tokenized = " ".join(norm_text.split())
            labels, probs = self._model.predict(tokenized, k=1)
            label, prob = labels[0], probs[0]
            return float(prob) if label == self.positive_label else 1 - float(prob)
        # if no model is loaded
        return self._fallback_score(norm_text)

    def is_high_quality(self, text: str) -> bool:
        return self.score(text) >= self.threshold

    def filter_corpus(self, texts: list) -> list:
        kept = []
        for t in texts:
            s = self.score(t)
            if s >= self.threshold:
                kept.append({"text": t, "score": s})
        return kept

# Example Code
if __name__ == "__main__":
    random.seed(0)

    raw_pools = {}
    for domain, cfg in DATASET_SOURCES.items():
        for dataset_name in cfg:
            parts = dataset_name.split(":")
            dataset_id = parts[0]
            dataset_name = parts[1] if len(parts) > 1 else None
            subtexts = load_dataset(dataset_id, name=dataset_name, split="train")
            text_in_raw_pools = raw_pools.get(domain, [])
            text_in_raw_pools.extend(
                row.get("text") or row.get("content") or "" for row in subtexts
            )
            raw_pools[domain] = text_in_raw_pools

    mixed_set = sample_mixed_dataset(raw_pools, total_samples=100)
    ratio_check = {
        d: sum(1 for x in mixed_set if x["domain"] == d) / len(mixed_set)
        for d in DATA_RATIO
    }

    model_path = "model_path" # fasttext分类器路径
    ufw_filter = DataFilter(model_path=None, threshold=0.5)
    sample_docs = raw_pools["en"][:5] + ["short."]

    kept_docs = ufw_filter.filter_corpus(raw_pools["en"])
    print(f"\n  过滤前文档数: {len(raw_pools['en'])}, 过滤后保留: {len(kept_docs)}")