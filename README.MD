# Bitácora: Searching for Relationship-Structure Formulas in Perovskites

This repository documents the workflow for extracting and analyzing perovskite-related papers from arXiv to identify relationship-structure formulas using Natural Language Processing techniques.

## Project Goal

The objective is to search for relationship-structure formulas in perovskite materials by analyzing scientific papers from arXiv, specifically focusing on condensed matter physics papers related to perovskites.

## Dataset Source

We use the **M1keR/arxiv_papers_filtered-en** dataset from Hugging Face, which contains parsed papers from arXiv. The dataset includes papers across multiple categories with their full text, abstracts, titles, metadata, and categorization.

### Available Categories

The dataset contains papers from various arXiv categories including:
- Computer Science (cs.*)
- Mathematics (math.*)
- Physics (physics.*, cond-mat.*)
- Quantitative Biology (q-bio.*)
- And many others...

**Full list of unique categories**: `['cs.AI', 'math.NA', 'cs.DB', 'math.RT', 'cond-mat.stat-mech', 'physics.gen-ph', 'hep-ph', 'cs.FL', 'math.GT', 'hep-th', 'physics.soc-ph', 'math.CV', 'cs.DM', 'quant-ph', 'math-ph', 'math.AT', 'cond-mat.mes-hall', 'math.MG', 'gr-qc', 'cs.CC', 'cs.CG', 'astro-ph', 'math.AG', 'nucl-th', 'cond-mat.soft', 'math.SG', 'math.PR', 'nlin.AO', 'hep-lat', 'cond-mat.str-el', 'cond-mat.dis-nn', 'cond-mat.supr-con', 'math.KT', 'math.DG', 'physics.flu-dyn', 'math.DS', 'math.GM', 'physics.acc-ph', 'nucl-ex', 'physics.ao-ph', 'math.AP', 'q-bio.TO', 'hep-ex', 'math.QA', 'math.HO', 'math.NT', 'math.FA', 'math.AC', 'cs.DS', 'q-bio.PE', 'cond-mat.mtrl-sci', 'cond-mat.other', 'q-bio.QM', 'nlin.CD', 'stat.AP', 'cs.NE', 'math.CO', 'physics.bio-ph', 'physics.chem-ph', 'physics.geo-ph', 'physics.atom-ph', 'math.RA', 'math.OC', 'cs.IT', 'nlin.SI', 'cs.CV', 'physics.optics', 'cs.LO', 'physics.data-an', 'math.SP', 'nlin.PS', 'math.OA', 'cs.CY', 'math.CA', 'cs.CR', 'math.LO', 'cs.HC', 'q-bio.NC', 'physics.plasm-ph', 'q-bio.BM', 'cs.IR', 'math.GR', 'physics.comp-ph', 'physics.hist-ph', 'cs.NA', 'q-fin.ST', 'physics.space-ph', 'physics.ins-det', 'cs.NI', 'physics.pop-ph', 'physics.class-ph', 'q-bio.MN', 'cs.GR', 'cs.LG', 'astro-ph.GA', 'astro-ph.SR', 'astro-ph.HE', 'cs.DC', 'cs.DL', 'astro-ph.CO', 'q-bio.GN', 'math.CT', 'astro-ph.EP', 'math.ST', 'astro-ph.IM', 'stat.ME', 'cs.SE', 'cond-mat.quant-gas', 'q-fin.PR', 'cs.GT', 'cs.PL', 'q-bio.SC', 'physics.ed-ph', 'q-fin.GN', 'stat.CO', 'cs.PF', 'q-fin.RM', 'cs.CE', 'physics.atm-clus', 'stat.ML', 'cs.OH', 'cs.SD', 'cs.SI', 'cs.MS', 'cs.SY', 'cs.OS', 'cs.CL', 'q-bio.CB', 'math.GN', 'cs.ET', 'cs.MM', 'cs.RO', 'cs.SC', 'stat.OT', 'q-bio.OT', 'cs.MA', 'cs.GL', 'q-fin.TR', 'physics.med-ph', 'cs.AR', 'q-fin.PM', 'nlin.CG', 'q-fin.MF', 'q-fin.EC', 'econ.GN', 'q-fin.CP', 'physics.app-ph', 'eess.SP', 'eess.IV', 'econ.EM', 'eess.AS', 'eess.SY', 'econ.TH', 'alg-geom', 'chao-dyn', 'cond-mat']`

**Focus**: We are interested only in `cond-mat` (condensed matter physics) papers related to perovskites.

## Workflow

### Step 1: Dataset Download (`download_dataset.py`)

**Purpose**: Download the full arXiv papers dataset from Hugging Face and save it locally for faster subsequent access.

**Process**:
1. Uses the Hugging Face `datasets` library to load the dataset
2. Requires Hugging Face CLI authentication: `huggingface-cli login`
3. Downloads the dataset with identifier: `M1keR/arxiv_papers_filtered-en`
4. Saves the dataset to disk in Apache Arrow format (`.arrow` files) for efficient storage and retrieval

**Code Logic**:
```python
from datasets import load_dataset

ds = load_dataset("M1keR/arxiv_papers_filtered-en")
ds.save_to_disk("arxiv_papers_filtered-en")
```

**Output**: 
- Directory: `arxiv_papers_filtered-en/`
- Contains sharded Arrow files (40 files) and metadata
- Total dataset size: ~295,033 papers

**Dataset Structure**:
- **Fields**: `['added', 'created', 'id', 'metadata', 'source', 'text', 'category', 'num_tokens']`
- **Metadata fields**: `['authors', 'license', 'provenance', 'submitter', 'url']`
- **Text field**: Contains concatenated title, abstract, and full paper text
- **Category field**: arXiv category classification (e.g., `cond-mat.mtrl-sci`, `cond-mat.str-el`)

### Step 2: Dataset Filtering (`filter_dataset.py`)

**Purpose**: Filter the dataset to retain only condensed matter physics papers that mention perovskites.

**Filtering Logic**:
1. **Category filtering**: Papers must belong to a `cond-mat.*` subcategory
   - Uses regex pattern: `^cond-mat\.` to match any condensed matter subcategory
   - Examples: `cond-mat.mtrl-sci`, `cond-mat.str-el`, `cond-mat.supr-con`, etc.
   
2. **Keyword filtering**: Papers must contain the word "perovskite" (case-insensitive)
   - Searches in the `text` field which includes title, abstract, and full text
   - Uses case-insensitive matching: `"perovskite" in text.lower()`

**Implementation Details**:
- Uses batched processing (`batched=True`) for efficiency
- Batch size: 10,000 examples per batch
- Returns boolean list indicating which examples pass the filter
- Shows progress bar during filtering operation

**Code Logic**:
```python
def filter_perovskite(batch):
    """Filter function that works on batches - returns list of booleans"""
    categories = batch["category"]
    texts = batch["text"]
    return [
        re.match(r"^cond-mat\.", cat) is not None and "perovskite" in text.lower()
        for cat, text in zip(categories, texts)
    ]

ds = ds.filter(
    filter_perovskite,
    batched=True,
    batch_size=10000,
    desc="Filtering for cond-mat perovskite papers"
)
ds.save_to_disk("arxiv_papers_en_perovskite")
```

**Output**: 
- Filtered dataset saved to: `arxiv_papers_en_perovskite/`
- Result: **1,677 papers** matching the criteria
- Contains only cond-mat papers mentioning perovskites

### Step 3: Working with Filtered Dataset (`work_ds_load.py`)

**Purpose**: Load the filtered dataset for further analysis (e.g., LangChain pipeline to extract relationship-structure formulas).

**Current Status**:
- Loads the filtered dataset from disk
- Confirms dataset size: 1,677 papers
- Next step: Create LangChain pipeline to search for relationship-structure formulas in the text

## Technical Notes

### Apache Arrow Format
The datasets are saved in Apache Arrow format (`.arrow` files), which provides:
- Efficient columnar storage
- Fast zero-copy reads
- Better memory efficiency for large datasets
- Native support in Hugging Face datasets library

### Why This Approach
1. **Efficiency**: Saving to disk avoids re-downloading on each run
2. **Reproducibility**: Filtered dataset can be reused for multiple analyses
3. **Scalability**: Batched processing handles large datasets efficiently
4. **Precision**: Regex filtering ensures we capture all cond-mat subcategories

## Results
- **Original dataset**: ~295,033 papers
- **Filtered dataset**: 1,677 papers (cond-mat + perovskite)
- **Reduction**: ~99.4% filtered out, keeping only relevant papers

## Next Steps

- Implement LangChain pipeline to extract relationship-structure formulas from the filtered papers
- Analyze the extracted formulas to identify patterns and relationships
- Document findings in thesis