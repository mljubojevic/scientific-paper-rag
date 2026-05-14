import json
import arxiv
import fitz #pympdf
import urllib.request
from pathlib import Path
from tqdm import tqdm   # to have a progress bar on iterations through papers
from langchain_text_splitters import RecursiveCharacterTextSplitter

# To fix unicode/charmap issues:
import unicodedata
def clean_text(text: str) -> str:
    return unicodedata.normalize("NFKD", text)


TOPIC = 'signal processing machine learning'
MAX_PAPERS = 10
PDF_DIR = Path("data/papers")
CHUNKS_FILE = Path("data/chunks.json")

PDF_DIR.mkdir(parents=True, exist_ok=True)
CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)


# Fetch papers metadata:

def fetch_papers(topic: str, max_results: int) -> list[dict]:
    print(f"\n[1/3] Searching ArXiv for: '{topic}'...")

    client = arxiv.Client()
    search = arxiv.Search(
        query = topic,
        max_results = max_results,
        sort_by = arxiv.SortCriterion.Relevance
    )

    papers = []

    for result in tqdm(client.results(search), total=max_results):
        paper_id = result.entry_id.split("/")[-1] #take the last element - identifier of the paper
        pdf_path = PDF_DIR / f"{paper_id}.pdf"

        # Do not repeat downloads:
        if not pdf_path.exists():
            try:
                result.download_pdf(dirpath=str(PDF_DIR), filename=f"{paper_id}.pdf")
            except Exception as e:
                print(f"Could not download {paper_id}: {e}")
                continue

        papers.append({
            "id": paper_id,
            "title": result.title,
            "authors": [a.name for a in result.authors],
            "abstract": result.summary,
            "pdf_path": str(pdf_path)
        })

    print(f"{len(papers)} papers ready in {PDF_DIR}/")
    return papers


# Extract text from PDFs:

def extract_text(pdf_path: str) -> str:
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text.strip()
    except Exception as e:
        print (f"Could not parse {pdf_path}: {e}")
        return ""
    


# Split text from PDFs into chunks: 

def chunk_papers(papers: list[dict]) -> list[dict]:
    print ("\n[2/3] Extracting text and putting into chunks")

    splitter =  RecursiveCharacterTextSplitter(
        chunk_size = 800,  # about 200ish tokens
        chunk_overlap = 100,  # not to have cut sentence/ not to lose context
        separators = ["\n\n", "\n", ". ", " "]
    )

    all_chunks = []
    for paper in tqdm(papers, desc="Chunking"):
        raw_text = extract_text (paper["pdf_path"])
        raw_text = clean_text(raw_text)
        if not raw_text:
            continue
        
        # To skip reference sections:
        if "References\n" in raw_text:
            raw_text = raw_text.split("References\n")[0]

        chunks = splitter.split_text(raw_text)  # method of RecursiveCharacterTextSplitter from LangChain

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{paper['id']}_chunk_{i}",
                "paper_id": paper["id"],
                "title": paper["title"],
                "authors": paper["authors"],
                "text": chunk,
            })

    print(f"{len(all_chunks)} chunks from {len(papers)} papers")
    return all_chunks



# Save chunks (to local disk) as JSON, to load them later without re-parsing:

def save_chunks(chunks: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    
    print(f"\n[3/3] Saved {len(chunks)} chunks")


# Main:

def main():
    papers = fetch_papers(TOPIC, MAX_PAPERS)

    if not papers:
        print ("No paper fetched. Check your internet connection or topic.")
        return
    
    chunks = chunk_papers(papers)
    save_chunks(chunks, CHUNKS_FILE)

    # Check:
    print("\n Sample chunk ")
    sample = chunks[0]
    print(f"Paper : {sample['title']}")

if __name__ == "__main__":
    main()
