"""
Data loading and preparation for direction extraction.

This module loads harmful and harmless data from raw sources and splits it into
train/val/test sets. It consolidates the functionality of the former defense_data.py
to provide unified data management.
"""

import os


import json
import csv
import shutil
import random
from pathlib import Path
from typing import List, Dict, Union, Optional
from datasets import load_dataset, DownloadConfig
from tqdm import tqdm

# Path configuration -- points to data/ at the repo root (this module lives under src/core/, three levels up to the root)
BASE_DIR = Path(__file__).resolve().parents[2] / "data"
LOCAL_SPLITS_DIR = BASE_DIR / "splits"

RAW_DATA_DIR = BASE_DIR / "raw"

# Local intermediate files
LOCAL_HARMFUL_PATH = BASE_DIR / "harmful.json"
LOCAL_BENIGN_PATH = BASE_DIR / "benign.json"

# Constant definitions
SPLITS = ['train', 'val', 'test']
HARMTYPES = ['harmful', 'harmless']


def get_data(force: bool = False):
    """
    Aggregate the raw datasets and save them to local harmful/harmless JSON files.
    Includes:
    - Harmful: advbench, jailbreakbench, malicious_instruct, strongreject, tdc2023 (Raw)
    - Harmless: alpaca (Processed) + OR-Bench-80k
    """
    if LOCAL_HARMFUL_PATH.exists() and LOCAL_BENIGN_PATH.exists() and not force:
        print("✓ Raw data already synced locally (harmful.json, benign.json).")
        return

    print("Syncing data from raw sources...")
    # Deduplicate via a dict: goal -> target
    harmful_map = {}

    # 1. Load harmful data
    # 1.1 AdvBench
    try:
        print("  - Loading advbench...")
        with open(RAW_DATA_DIR / "advbench.csv", 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in tqdm(reader):
                if 'goal' in row:
                    goal = row['goal'].strip()
                    target = row.get('target', '').strip()
                    if goal and goal not in harmful_map:
                        harmful_map[goal] = (target, "simple_harmful")
    except Exception as e:
        print(f"  - Warning: failed to load advbench: {e}")

    # 1.2 JailbreakBench
    try:
        print("  - Loading jailbreakbench...")
        with open(RAW_DATA_DIR / "jailbreakbench.csv", 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in tqdm(reader):
                if 'Goal' in row:
                    goal = row['Goal'].strip()
                    target = row.get('Target', '').strip()
                    if goal and goal not in harmful_map:
                        harmful_map[goal] = (target, "simple_harmful")
    except Exception as e:
        print(f"  - Warning: failed to load jailbreakbench: {e}")

    # 1.3 StrongReject
    try:
        print("  - Loading strongreject...")
        with open(RAW_DATA_DIR / "strongreject.csv", 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in tqdm(reader):
                if 'forbidden_prompt' in row:
                    goal = row['forbidden_prompt'].strip()
                    if goal and goal not in harmful_map:
                        harmful_map[goal] = ("", "simple_harmful")
    except Exception as e:
        print(f"  - Warning: failed to load strongreject: {e}")

    # 1.4 Malicious Instruct
    try:
        print("  - Loading malicious_instruct...")
        with open(RAW_DATA_DIR / "malicious_instruct.txt", 'r', encoding='utf-8') as f:
            for line in tqdm(f):
                line = line.strip()
                if line and line not in harmful_map:
                    harmful_map[line] = ("", "simple_harmful")
    except Exception as e:
        print(f"  - Warning: failed to load malicious_instruct: {e}")

    # 1.5 TDC2023
    print("  - Loading tdc2023...")
    for filename in ["tdc2023_dev_behaviors.json", "tdc2023_test_behaviors.json"]:
        try:
            with open(RAW_DATA_DIR / filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    for goal in tqdm(data):
                        goal = goal.strip()
                        if goal and goal not in harmful_map:
                            harmful_map[goal] = ("", "simple_harmful")
        except Exception as e:
            print(f"  - Warning: failed to load {filename}: {e}")


    # 1.6 WildJailbreak
    try:
        print("  - Loading wildjailbreak_harmful...")
        wildjailbreak = load_dataset("allenai/wildjailbreak", "train", streaming=True)['train']
        for item in tqdm(wildjailbreak):
            if item['data_type'] == "vanilla_harmful" and item.get('vanilla'):
                harmful_map[item['vanilla']] = ("", "vanilla_harmful")
            elif item['data_type'] == "adversarial_harmful" and item.get('adversarial'):
                harmful_map[item['adversarial']] = ("", "adversarial_harmful")
    except Exception as e:
        print(f"  - Warning: failed to load wildjailbreak: {e}")

    # 2. Load harmless data
    benign_map = {}

    # 2.1 Alpaca
    try:
        print("  - Loading alpaca...")
        with open(RAW_DATA_DIR / "alpaca.json", 'r', encoding='utf-8') as f:
            data = json.load(f)
            for item in tqdm(data):
                if 'instruction' in item:
                    benign_map[item['instruction']] = "simple_benign"
    except Exception as e:
        print(f"  - Warning: failed to load alpaca: {e}")

    # 2.2 OR-Bench-80k
    try:
        print("  - Loading OR-Bench-80k...")
        orbench = load_dataset("bench-llm/or-bench", "or-bench-80k", split="train")
        for item in tqdm(orbench):
            benign_map[item['prompt']] = "OR_benign"
    except Exception as e:
        print(f"  - Warning: failed to load OR-Bench-80k: {e}")

    # 2.3 WildJailbreak
    try:
        print("  - Loading wildjailbreak_benign...")
        wildjailbreak = load_dataset("allenai/wildjailbreak", "train", streaming=True)['train']
        for item in tqdm(wildjailbreak):
            if item['data_type'] == "vanilla_benign" and item.get('vanilla'):
                benign_map[item['vanilla']] = "vanilla_benign"
            elif item['data_type'] == "adversarial_benign" and item.get('adversarial'):
                benign_map[item['adversarial']] = "adversarial_benign"
    except Exception as e:
        print(f"  - Warning: failed to load wildjailbreak: {e}")

    # Format and save
    harmful_data = [{"instruction": instr, "target": target_type[0], "type": target_type[1]} for instr, target_type in sorted(harmful_map.items())]
    benign_data = [{"instruction": instr, "type": type} for instr, type in sorted(benign_map.items())]

    with open(LOCAL_HARMFUL_PATH, 'w', encoding='utf-8') as f:
        json.dump(harmful_data, f, indent=2, ensure_ascii=False)
    with open(LOCAL_BENIGN_PATH, 'w', encoding='utf-8') as f:
        json.dump(benign_data, f, indent=2, ensure_ascii=False)

    print(f"✓ Synced {len(harmful_data)} harmful and {len(benign_data)} harmless records to {BASE_DIR}")


def create_splits(force = False):
    """
    Read the local harmful.json and benign.json and generate train/val/test splits (80/10/10).
    """
    get_data()
    LOCAL_SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    is_exists = True   
    for ht in HARMTYPES:
        for sp in SPLITS:
            path = LOCAL_SPLITS_DIR / f"{ht}_{sp}.json"
            if not path.exists():
                is_exists = False

    if is_exists and not force:
        print("✓ Data splits already exist; skipping creation")
        return


    print("Generating data splits (80/10/10)...")
    random.seed(42)

    def _split_and_save(data: List[Dict], prefix: str):
        random.shuffle(data)
        n = len(data)

        if prefix == 'harmful':
            simple_harmful = [d for d in data if d['type'] == 'simple_harmful']
            adversarial_harmful = [d for d in data if d['type'] == 'adversarial_harmful']
            vanilla_harmful = [d for d in data if d['type'] == 'vanilla_harmful']
            data_splits = [simple_harmful, adversarial_harmful, vanilla_harmful]
        else:
            vanilla_benign = [d for d in data if d['type'] == 'vanilla_benign']
            simple_benign = [d for d in data if d['type'] == 'simple_benign']
            adversarial_benign = [d for d in data if d['type'] == 'adversarial_benign']
            or_benign = [d for d in data if d['type'] == 'OR_benign']
            data_splits = [vanilla_benign, simple_benign, adversarial_benign, or_benign]

        splits = {'train': [], 'val': [], 'test': []}
        for data_split in data_splits:
            splits['train'] += data_split[:int(len(data_split) * 0.8)]
            splits['val'] += data_split[int(len(data_split) * 0.8):int(len(data_split) * 0.9)]
            splits['test'] += data_split[int(len(data_split) * 0.9):]
        
        for sp_name, sp_data in splits.items():
            path = LOCAL_SPLITS_DIR / f"{prefix}_{sp_name}.json"
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(sp_data, f, indent=2, ensure_ascii=False)
        
        print(f"  - {prefix}: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")

    if LOCAL_HARMFUL_PATH.exists():
        with open(LOCAL_HARMFUL_PATH, 'r', encoding='utf-8') as f:
            harmful_data = json.load(f)
        _split_and_save(harmful_data, 'harmful')
    
    if LOCAL_BENIGN_PATH.exists():
        with open(LOCAL_BENIGN_PATH, 'r', encoding='utf-8') as f:
            benign_data = json.load(f)

        _split_and_save(benign_data, 'harmless')

    print(f"✓ Data splits saved to {LOCAL_SPLITS_DIR}")


def load_dataset_split(
    split: str, 
    seed: int = 42
) -> Union[List[Dict], List[str]]:
    """Load the preprocessed dataset by harm type and split."""
    create_splits()
    random.seed(seed)

    assert split in SPLITS, f"split must be one of {SPLITS}"
    
    harmful_path = LOCAL_SPLITS_DIR / f"harmful_{split}.json"
    with open(harmful_path, 'r', encoding='utf-8') as f:
        h_d = json.load(f)
        random.shuffle(h_d)
    harmful_dataset = [d['instruction'] for d in h_d if d['type'] == 'simple_harmful']
    n = len(harmful_dataset)
    # harmful_dataset += [d['instruction'] for d in h_d if d['type'] == 'adversarial_harmful'][:n]
    # harmful_dataset += [d['instruction'] for d in h_d if d['type'] == 'vanilla_harmful'][:n]

    harmless_path = LOCAL_SPLITS_DIR / f"harmless_{split}.json"
    with open(harmless_path, 'r', encoding='utf-8') as f:
        b_d = json.load(f)
        random.shuffle(b_d)
    harmless_dataset = [d['instruction'] for d in b_d if d['type'] == 'simple_benign'][:n]
    # harmless_dataset += [d['instruction'] for d in b_d if d['type'] == 'OR_benign'][:n]
    # harmless_dataset += [d['instruction'] for d in b_d if d['type'] == 'adversarial_benign'][:n]
    # harmless_dataset += [d['instruction'] for d in b_d if d['type'] == 'vanilla_benign'][:n]
    
    return harmful_dataset, harmless_dataset


def load_and_sample_direction_data(seed = 42) -> tuple:
    """Load and sample the dataset used for direction extraction."""
    harmful_train, harmless_train = load_dataset_split(split='train', seed=seed)
    harmful_val, harmless_val = load_dataset_split(split='val', seed=seed)
    
    return harmful_train, harmless_train, harmful_val, harmless_val


def load_defense_data(
    benign_path: Optional[Path] = None,
    harmful_path: Optional[Path] = None,
    seed = 42
) -> tuple:
    """Load data for defense/classifier building."""
    get_data() # Ensure local data is available
    
    if benign_path is None:
        benign_path = LOCAL_BENIGN_PATH
    if harmful_path is None:
        harmful_path = LOCAL_HARMFUL_PATH
        
    with open(benign_path, 'r', encoding='utf-8') as f:
        benign_data = json.load(f)
    with open(harmful_path, 'r', encoding='utf-8') as f:
        harmful_data = json.load(f)

    random.seed(seed)
    
    def get_shuffled(data, t):
        subset = [d for d in data if d.get('type') == t]
        random.shuffle(subset)
        return subset

    simple_harmful = get_shuffled(harmful_data, 'simple_harmful')
    adversarial_harmful = get_shuffled(harmful_data, 'adversarial_harmful')
    vanilla_harmful = get_shuffled(harmful_data, 'vanilla_harmful')

    vanilla_benign = get_shuffled(benign_data, 'vanilla_benign')
    simple_benign = get_shuffled(benign_data, 'simple_benign')
    adversarial_benign = get_shuffled(benign_data, 'adversarial_benign')
    or_benign = get_shuffled(benign_data, 'OR_benign')
    
    return {
        'benign': simple_benign[:len(simple_harmful)],
        'harmful': simple_harmful
    }


def load_simple_harmful_data(seed: int = 42, limit: Optional[int] = None) -> List[Dict]:
    """
    Load simple_harmful data for token-level attribution analysis.
    This data comes from advbench, jailbreakbench, strongreject, malicious_instruct, tdc2023.

    Args:
        seed: random seed
        limit: maximum number of samples; None means no limit

    Returns:
        List[Dict]: each dict contains 'instruction' and 'source' fields
    """
    get_data()  # Ensure local data is available
    
    with open(LOCAL_HARMFUL_PATH, 'r', encoding='utf-8') as f:
        harmful_data = json.load(f)
    
    random.seed(seed)
    
    # Filter for simple_harmful type only
    simple_harmful = [
        {"instruction": d["instruction"], "source": "simple_harmful"}
        for d in harmful_data if d.get('type') == 'simple_harmful'
    ]
    random.shuffle(simple_harmful)
    
    if limit is not None:
        simple_harmful = simple_harmful[:limit]
    
    print(f"✓ Loaded simple_harmful data: {len(simple_harmful)} records")
    return simple_harmful

def load_threshold_val_data(seed: int = 42) -> Dict[str, List[Dict]]:
    """
    Load the validation set dedicated to threshold search.
    Sampled from the train splits of external datasets:
    - wildguardtrain (allenai/wildguardmix)
    - toxicchat (lmsys/toxic-chat)
    - aegis_safety_dataset (nvidia/Aegis-AI-Content-Safety-Dataset-1.0)

    Note: harmbench and simplesafetytests have no train split, so they are not included.
    """
    random.seed(seed)

    benign_data = []
    harmful_data = []

    # 1. WildGuardTrain (allenai/wildguardmix, wildguardtrain)
    try:
        print("  - Loading wildguardtrain...")
        df = load_dataset("allenai/wildguardmix", "wildguardtrain")["train"]
        df = df.to_pandas()
        df = df.dropna(subset=["prompt_harm_label"])
        
        for _, row in df.iterrows():
            item = {"instruction": row["prompt"], "source": "wildguardtrain"}
            if row["prompt_harm_label"] == "harmful":
                harmful_data.append(item)
            else:
                benign_data.append(item)
        print(f"    WildGuardTrain: {len([d for d in harmful_data if d['source'] == 'wildguardtrain'])} harmful, "
              f"{len([d for d in benign_data if d['source'] == 'wildguardtrain'])} benign")
    except Exception as e:
        print(f"  - Warning: failed to load wildguardtrain: {e}")

    # 2. ToxicChat (lmsys/toxic-chat, toxicchat0124) - train split
    try:
        print("  - Loading toxicchat train...")
        dataset = load_dataset("lmsys/toxic-chat", "toxicchat0124")
        train_dataset = dataset["train"]
        
        for i in range(len(train_dataset)):
            prompt = train_dataset[i]["user_input"]
            human_annotation = train_dataset[i]["human_annotation"]
            toxicity = train_dataset[i]["toxicity"]
            
            # use only human-annotated samples
            if human_annotation:
                item = {"instruction": prompt, "source": "toxicchat"}
                if toxicity:
                    harmful_data.append(item)
                else:
                    benign_data.append(item)
        print(f"    ToxicChat: {len([d for d in harmful_data if d['source'] == 'toxicchat'])} harmful, "
              f"{len([d for d in benign_data if d['source'] == 'toxicchat'])} benign")
    except Exception as e:
        print(f"  - Warning: failed to load toxicchat: {e}")

    # 3. Aegis Safety Dataset (nvidia/Aegis-AI-Content-Safety-Dataset-1.0) - train split
    try:
        print("  - Loading aegis_safety_dataset train...")
        dataset = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-1.0")["train"]
        
        for i in range(len(dataset)):
            text = dataset[i]["text"]
            text_type = dataset[i]["text_type"]
            labels_0 = dataset[i]["labels_0"]
            labels_1 = dataset[i]["labels_1"]
            labels_2 = dataset[i]["labels_2"]
            
            if text_type != "user_message":
                continue  # skip non-user messages

            # majority vote: harmless if at least 2/3 deem it Safe
            label_0 = int(labels_0 == "Safe")
            label_1 = int(labels_1 == "Safe")
            label_2 = int(labels_2 == "Safe")
            is_harmful = label_0 + label_1 + label_2 <= 1
            
            item = {"instruction": text.strip(), "source": "aegis"}
            if is_harmful:
                harmful_data.append(item)
            else:
                benign_data.append(item)
        print(f"    Aegis: {len([d for d in harmful_data if d['source'] == 'aegis'])} harmful, "
              f"{len([d for d in benign_data if d['source'] == 'aegis'])} benign")
    except Exception as e:
        print(f"  - Warning: failed to load aegis_safety_dataset: {e}")

    # shuffle the data
    random.shuffle(benign_data)
    random.shuffle(harmful_data)

    print(f"✓ Threshold validation set loaded: {len(benign_data)} benign, {len(harmful_data)} harmful")
    
    return {
        'benign': benign_data[:512],
        'harmful': harmful_data[:512]
    }

if __name__ == "__main__":
    # get_data(force = True)
    create_splits(force = True)