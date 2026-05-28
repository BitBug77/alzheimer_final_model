from __future__ import annotations

import html
import re
import shutil
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = Path("/home/aashriya/Downloads")
OUTPUT_DIR = ROOT / "docs" / "generated_thesis"
ASSET_DIR = OUTPUT_DIR / "assets"
DOCX_PATH = OUTPUT_DIR / "Multi-Stage_Diagnostic_Framework_Using_Lifestyle_Voice_and_MRI_Data.docx"
HTML_PATH = OUTPUT_DIR / "multi_stage_diagnostic_framework.html"

MODEL_DOC = DOWNLOADS / "model_docs.docx"
MRI_FILTER_DOC = DOWNLOADS / "Brain_MRI_Filter_ResNet50_Documentation.docx"
RESNET_DOC = DOWNLOADS / "ResNet50_Module_Documentation (1).docx"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


@dataclass
class ParagraphBlock:
    text: str
    images: list[Path]


@dataclass
class TableBlock:
    rows: list[list[str]]


def block_text(block: ParagraphBlock | TableBlock) -> str:
    return block.text.strip() if isinstance(block, ParagraphBlock) else ""


def clean_output_dir() -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)


def text_of(elem: ET.Element) -> str:
    parts = []
    for node in elem.findall(".//w:t", NS):
        parts.append(node.text or "")
    return "".join(parts).strip()


def extract_blocks(docx_path: Path, doc_prefix: str) -> list[ParagraphBlock | TableBlock]:
    blocks: list[ParagraphBlock | TableBlock] = []
    with zipfile.ZipFile(docx_path) as archive:
        rels = {}
        rels_path = "word/_rels/document.xml.rels"
        if rels_path in archive.namelist():
            rel_root = ET.fromstring(archive.read(rels_path))
            for rel in rel_root:
                rels[rel.attrib["Id"]] = rel.attrib["Target"]

        root = ET.fromstring(archive.read("word/document.xml"))
        body = root.find("w:body", NS)
        if body is None:
            return blocks

        image_counter = 0

        for child in body:
            tag = child.tag.split("}")[-1]

            if tag == "p":
                text = text_of(child)
                images: list[Path] = []
                for blip in child.findall(".//a:blip", NS):
                    rel_id = blip.attrib.get(f"{{{NS['r']}}}embed")
                    target = rels.get(rel_id)
                    if not target:
                        continue
                    image_counter += 1
                    source_name = f"word/{target}" if not target.startswith("word/") else target
                    suffix = Path(target).suffix or ".png"
                    out_path = ASSET_DIR / f"{doc_prefix}_{image_counter}{suffix}"
                    out_path.write_bytes(archive.read(source_name))
                    images.append(out_path)
                if text or images:
                    blocks.append(ParagraphBlock(text=text, images=images))

            if tag == "tbl":
                rows: list[list[str]] = []
                for row in child.findall(".//w:tr", NS):
                    row_values = []
                    for cell in row.findall("w:tc", NS):
                        row_values.append(text_of(cell))
                    if row_values:
                        rows.append(row_values)
                if rows:
                    blocks.append(TableBlock(rows=rows))
    return blocks


def is_heading(text: str) -> int | None:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped in {
        "Models Used",
        "Voice",
        "Lifestyle",
        "Procedure",
        "Summary",
        "Preprocessing",
        "Combining both models",
        "ResNet50 Module Documentation",
        "Brain MRI Filter Documentation",
    }:
        return 2
    if re.fullmatch(r"\d+\.\s+.+", stripped):
        return 3
    if len(stripped) <= 70 and stripped == stripped.title():
        return 3
    if stripped.isupper() and len(stripped) <= 40:
        return 3
    return None


def looks_like_code_line(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith(("from ", "import ", "def ", "return ", "if ", "for ", "while ", "print(")):
        return True
    if "=" in stripped and not stripped.endswith(".") and len(stripped) < 140:
        return True
    if stripped in {"}", "])", "])", ")", "]", "main()", "Code:"}:
        return True
    return False


def render_table(block: TableBlock) -> str:
    rows_html = []
    for row_index, row in enumerate(block.rows):
        cell_tag = "th" if row_index == 0 else "td"
        cells = "".join(f"<{cell_tag}>{html.escape(cell)}</{cell_tag}>" for cell in row)
        rows_html.append(f"<tr>{cells}</tr>")
    return "<table>" + "".join(rows_html) + "</table>"


def render_paragraph(block: ParagraphBlock) -> str:
    pieces = []
    text = block.text.strip()

    if block.images:
        for image_path in block.images:
            pieces.append(
                f'<div class="figure"><img src="{html.escape(image_path.resolve().as_uri())}" alt="Embedded figure" /></div>'
            )

    if text:
        heading_level = is_heading(text)
        if heading_level is not None:
            pieces.append(f"<h{heading_level}>{html.escape(text)}</h{heading_level}>")
        elif looks_like_code_line(text):
            pieces.append(f"<pre>{html.escape(text)}</pre>")
        elif text.startswith(("• ", "1. ", "2. ", "3. ", "4. ", "5. ", "6. ", "7. ", "8. ", "9. ")):
            pieces.append(f'<p class="compact">{html.escape(text)}</p>')
        else:
            pieces.append(f"<p>{html.escape(text)}</p>")
    return "".join(pieces)


def render_source_section(title: str, blocks: list[ParagraphBlock | TableBlock], skip_titles: set[str] | None = None) -> str:
    html_parts = [f'<section class="page-break"><h1>{html.escape(title)}</h1>']
    skip_titles = skip_titles or set()
    for block in blocks:
        if isinstance(block, ParagraphBlock) and block.text.strip() in skip_titles and not block.images:
            continue
        if isinstance(block, ParagraphBlock) and block.text.strip() == "Combining both models":
            continue
        if isinstance(block, ParagraphBlock):
            html_parts.append(render_paragraph(block))
        else:
            html_parts.append(render_table(block))
    html_parts.append("</section>")
    return "".join(html_parts)


def build_preprocessing_section() -> str:
    paragraphs = [
        "The workflow in this project uses separate preprocessing paths for the structured-data branch and the MRI branch, and both paths are prepared before their respective models are used. On the structured-data side, the voice pipeline first loads the uploaded WAV file, converts stereo audio to mono when needed, converts sample values into float format, removes invalid values, subtracts the mean, resamples the signal to 16 kHz, applies a 60 Hz high-pass filter, applies Wiener denoising, reduces the estimated noise floor, normalizes the peak amplitude, trims the signal to the voiced region, and rejects very short samples. After that, the pipeline frames the audio and extracts acoustic values such as CTP_F0 SD(st), CTP_Intensity SD(dB), CTP_DPI(ms), CTP_RST(-/s), CTP_EST, CTP_Voiced Rate(1/s), CTP_Hesitation Ratio, and CTP_Energy Mean(Pa^2·s). If a transcript is available, the system tokenizes the text and derives the language-based CTP features from the transcript, and then age, sex, and MMSE are added to the combined feature set before prediction.",
        "For the XGBoost-based structured models, the project code converts the selected columns into numeric form, strips extra spaces from column names, removes identifier and target-only fields, and then applies median imputation and feature scaling inside the model pipeline before classification. In the Xunfei feature-selection pipeline, the columns ad, id, CTP_MFCC, and CTP_TF-IDF are removed before feature ranking, and the ranked subsets are evaluated through the same preprocessing pipeline. In the lifestyle training notebook, the dataset is split into feature and target columns, numerical features use median imputation with scaling, categorical features use most-frequent imputation with one-hot encoding, and the transformed values are passed into XGBoost for training.",
        "For the MRI branch, the ResNet50 training workflow reads MRI images from the four class folders, converts each image from BGR to RGB, resizes it to 128 x 128, stores it as a NumPy array, and balances the dataset to the target class count before the train-test split. In the MRI filter documentation, every candidate MRI image is loaded, converted to RGB, resized to 224 x 224, converted to float32, and prepared before deep feature extraction and heuristic scoring. In this way, the structured-data branch and the MRI branch are both preprocessed first, and each branch is then passed to its own model inside the multi-stage diagnostic framework.",
    ]
    body = "".join(f"<p>{html.escape(paragraph)}</p>" for paragraph in paragraphs)
    return f'<section class="page-break"><h1>Preprocessing</h1>{body}</section>'


def build_html() -> str:
    model_blocks = extract_blocks(MODEL_DOC, "model")
    resnet_blocks = extract_blocks(RESNET_DOC, "resnet")
    filter_blocks = extract_blocks(MRI_FILTER_DOC, "mri_filter")

    # The generated HTML and images live in the same folder so LibreOffice can embed them.
    for asset in ASSET_DIR.iterdir():
        shutil.copy2(asset, OUTPUT_DIR / asset.name)

    title_page = """
    <section class="title-page">
      <div class="title-wrap">
        <h1>Multi-Stage Diagnostic Framework Using Lifestyle, Voice, and MRI Data</h1>
      </div>
    </section>
    """

    document = [
        "<!DOCTYPE html>",
        "<html><head><meta charset='utf-8'>",
        """
        <style>
          @page { size: A4; margin: 1in 0.9in 1in 0.9in; }
          body {
            font-family: "Times New Roman", serif;
            font-size: 12pt;
            line-height: 1.5;
            color: #111;
          }
          .title-page {
            page-break-after: always;
            min-height: 90vh;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
          }
          .title-wrap h1 {
            font-size: 22pt;
            line-height: 1.4;
            font-weight: bold;
            margin: 0;
          }
          .page-break { page-break-before: always; }
          h1 {
            font-size: 18pt;
            text-align: center;
            margin: 0 0 18pt 0;
            text-transform: none;
          }
          h2 {
            font-size: 15pt;
            margin: 16pt 0 8pt 0;
          }
          h3 {
            font-size: 13pt;
            margin: 12pt 0 6pt 0;
          }
          p, pre {
            margin: 0 0 8pt 0;
            text-align: justify;
            white-space: pre-wrap;
            word-break: break-word;
          }
          .compact { margin-bottom: 4pt; }
          pre {
            font-family: "Courier New", monospace;
            font-size: 10pt;
            background: #f7f7f7;
            border: 1px solid #d9d9d9;
            padding: 7pt;
          }
          table {
            width: 100%;
            border-collapse: collapse;
            margin: 8pt 0 12pt 0;
            font-size: 11pt;
          }
          th, td {
            border: 1px solid #444;
            padding: 5pt 6pt;
            vertical-align: top;
          }
          th {
            background: #efefef;
            text-align: left;
          }
          .figure {
            margin: 10pt 0 8pt 0;
            text-align: center;
          }
          .figure img {
            max-width: 100%;
            max-height: 8.4in;
          }
        </style>
        """,
        "</head><body>",
        title_page,
        render_source_section(
            "Models Used",
            model_blocks,
            skip_titles={"Models Used", "Preprocessing"},
        ),
        render_source_section(
            "ResNet50",
            resnet_blocks,
            skip_titles={"ResNet50 Module Documentation"},
        ),
        render_source_section(
            "Brain MRI Filter",
            filter_blocks,
            skip_titles={"Brain MRI Filter Documentation"},
        ),
        build_preprocessing_section(),
        "</body></html>",
    ]
    return "".join(document)


def xml_escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def w_t(text: str) -> str:
    text = xml_escape(text)
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


def paragraph_xml(text: str, style: str | None = None, page_break_before: bool = False) -> str:
    props = []
    if style:
        props.append(f'<w:pStyle w:val="{style}"/>')
    if page_break_before:
        props.append("<w:pageBreakBefore/>")
    ppr = f"<w:pPr>{''.join(props)}</w:pPr>" if props else ""
    return f"<w:p>{ppr}{w_t(text)}</w:p>"


def image_paragraph_xml(rel_id: str, image_name: str, width_px: int, height_px: int, doc_pr_id: int) -> str:
    max_width_emu = int(6.0 * 914400)
    dpi = 96
    width_emu = int(width_px / dpi * 914400)
    height_emu = int(height_px / dpi * 914400)
    if width_emu > max_width_emu and width_emu > 0:
        scale = max_width_emu / width_emu
        width_emu = int(width_emu * scale)
        height_emu = int(height_emu * scale)
    return f"""
    <w:p>
      <w:pPr><w:jc w:val="center"/></w:pPr>
      <w:r>
        <w:drawing>
          <wp:inline distT="0" distB="0" distL="0" distR="0"
            xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">
            <wp:extent cx="{width_emu}" cy="{height_emu}"/>
            <wp:docPr id="{doc_pr_id}" name="{xml_escape(image_name)}"/>
            <a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
              <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
                <pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
                  <pic:nvPicPr>
                    <pic:cNvPr id="{doc_pr_id}" name="{xml_escape(image_name)}"/>
                    <pic:cNvPicPr/>
                  </pic:nvPicPr>
                  <pic:blipFill>
                    <a:blip r:embed="{rel_id}"/>
                    <a:stretch><a:fillRect/></a:stretch>
                  </pic:blipFill>
                  <pic:spPr>
                    <a:xfrm>
                      <a:off x="0" y="0"/>
                      <a:ext cx="{width_emu}" cy="{height_emu}"/>
                    </a:xfrm>
                    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                  </pic:spPr>
                </pic:pic>
              </a:graphicData>
            </a:graphic>
          </wp:inline>
        </w:drawing>
      </w:r>
    </w:p>
    """


def table_xml(rows: list[list[str]]) -> str:
    row_xml = []
    for row in rows:
        cell_xml = []
        for cell in row:
            cell_xml.append(
                "<w:tc><w:tcPr><w:tcW w:w=\"0\" w:type=\"auto\"/></w:tcPr>"
                + paragraph_xml(cell)
                + "</w:tc>"
            )
        row_xml.append("<w:tr>" + "".join(cell_xml) + "</w:tr>")
    return (
        "<w:tbl>"
        "<w:tblPr>"
        "<w:tblW w:w=\"0\" w:type=\"auto\"/>"
        "<w:tblBorders>"
        "<w:top w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "<w:left w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "<w:bottom w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "<w:right w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "<w:insideH w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "<w:insideV w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>"
        "</w:tblBorders>"
        "</w:tblPr>"
        + "".join(row_xml)
        + "</w:tbl>"
    )


def style_for_text(text: str, default_title: str | None = None) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    if default_title and stripped == default_title:
        return "Heading1"
    level = is_heading(stripped)
    if level == 2:
        return "Heading2"
    if level == 3:
        return "Heading3"
    return None


def index_of_title(blocks: list[ParagraphBlock | TableBlock], title: str) -> int:
    for index, block in enumerate(blocks):
        if isinstance(block, ParagraphBlock) and block.text.strip() == title:
            return index
    raise ValueError(f"Could not find title: {title}")


def slice_blocks(
    blocks: list[ParagraphBlock | TableBlock],
    start_title: str,
    end_title: str | None = None,
) -> list[ParagraphBlock | TableBlock]:
    start_index = index_of_title(blocks, start_title)
    end_index = len(blocks) if end_title is None else index_of_title(blocks, end_title)
    return blocks[start_index:end_index]


def paragraph_after_title(blocks: list[ParagraphBlock | TableBlock], title: str, offset: int = 1) -> str:
    index = index_of_title(blocks, title)
    for candidate in blocks[index + offset :]:
        if isinstance(candidate, ParagraphBlock) and candidate.text.strip():
            return candidate.text.strip()
    raise ValueError(f"No paragraph found after title: {title}")


def build_docx_document() -> tuple[str, str, dict[str, Path]]:
    model_blocks = extract_blocks(MODEL_DOC, "model")
    resnet_blocks = extract_blocks(RESNET_DOC, "resnet")
    filter_blocks = extract_blocks(MRI_FILTER_DOC, "mri_filter")

    xgb_blocks = slice_blocks(model_blocks, "XG-BOOST", "Voice")
    voice_blocks = slice_blocks(model_blocks, "Voice", "Lifestyle")
    lifestyle_blocks = slice_blocks(model_blocks, "Lifestyle", "Combining both models")
    resnet_model_blocks = slice_blocks(resnet_blocks, "ResNet50 Module Documentation", "3. Libraries Used and Why")
    resnet_detail_blocks = slice_blocks(resnet_blocks, "3. Libraries Used and Why")
    filter_detail_blocks = slice_blocks(filter_blocks, "Brain MRI Filter Documentation")

    body_parts = []
    relationships = [
        ('rId1', 'styles.xml', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles'),
        ('rId2', 'settings.xml', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings'),
    ]
    media_files: dict[str, Path] = {}
    next_rel = 3
    next_doc_pr = 1

    def add_section_heading(title: str, first: bool = False) -> None:
        body_parts.append(paragraph_xml(title, style="Title" if first else "Heading1", page_break_before=not first))

    def add_subheading(title: str) -> None:
        body_parts.append(paragraph_xml(title, style="Heading2"))

    def add_minor_heading(title: str) -> None:
        body_parts.append(paragraph_xml(title, style="Heading3"))

    def add_blocks(blocks: list[ParagraphBlock | TableBlock], skip_titles: set[str] | None = None) -> None:
        nonlocal next_rel, next_doc_pr
        skip_titles = skip_titles or set()
        for block in blocks:
            if isinstance(block, ParagraphBlock):
                text = block.text.strip()
                if text in skip_titles or text == "Combining both models":
                    continue
                for image_path in block.images:
                    media_name = f"image_{next_rel}{image_path.suffix.lower()}"
                    rel_id = f"rId{next_rel}"
                    relationships.append(
                        (
                            rel_id,
                            f"media/{media_name}",
                            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
                        )
                    )
                    media_files[media_name] = image_path
                    from PIL import Image

                    with Image.open(image_path) as img:
                        width_px, height_px = img.size
                    body_parts.append(
                        image_paragraph_xml(rel_id, media_name, width_px, height_px, next_doc_pr)
                    )
                    next_rel += 1
                    next_doc_pr += 1
                if text:
                    paragraph_style = style_for_text(text)
                    if looks_like_code_line(text):
                        paragraph_style = "Code"
                    body_parts.append(paragraph_xml(text, style=paragraph_style))
            else:
                body_parts.append(table_xml(block.rows))

    abstract_paragraphs = [
        paragraph_after_title(lifestyle_blocks, "Lifestyle"),
        paragraph_after_title(voice_blocks, "Introduction"),
        paragraph_after_title(resnet_detail_blocks, "11. Final Evaluation"),
    ]

    toc_lines = [
        "ABSTRACT",
        "TABLE OF CONTENTS",
        "CHAPTER 1 INTRODUCTION",
        "CHAPTER 2 MODELS USED",
        "CHAPTER 3 VOICE MODEL",
        "How the TOP-15 features were selected",
        "Final 15-Feature Set",
        "CHAPTER 4 LIFESTYLE MODEL",
        "CHAPTER 5 MRI MODEL",
        "CHAPTER 6 BRAIN MRI FILTER",
        "CHAPTER 7 COMBINED PREPROCESSING",
    ]

    add_section_heading("Multi-Stage Diagnostic Framework Using Lifestyle, Voice, and MRI Data", first=True)
    body_parts.append(paragraph_xml("Thesis Project", style="Heading2"))

    add_section_heading("ABSTRACT")
    for paragraph in abstract_paragraphs:
        body_parts.append(paragraph_xml(paragraph))

    add_section_heading("TABLE OF CONTENTS")
    for line in toc_lines:
        body_parts.append(paragraph_xml(line))

    add_section_heading("CHAPTER 1 INTRODUCTION")
    intro_paragraphs = [
        paragraph_after_title(lifestyle_blocks, "Lifestyle"),
        paragraph_after_title(voice_blocks, "Introduction"),
        paragraph_after_title(resnet_model_blocks, "1. Module Task"),
    ]
    for paragraph in intro_paragraphs:
        body_parts.append(paragraph_xml(paragraph))

    add_section_heading("CHAPTER 2 MODELS USED")
    add_subheading("XGBoost")
    add_blocks(xgb_blocks, skip_titles={"XG-BOOST"})
    add_subheading("ResNet50")
    add_blocks(resnet_model_blocks, skip_titles={"ResNet50 Module Documentation"})

    add_section_heading("CHAPTER 3 VOICE MODEL")
    add_blocks(voice_blocks, skip_titles={"Voice"})

    add_section_heading("CHAPTER 4 LIFESTYLE MODEL")
    add_blocks(lifestyle_blocks, skip_titles={"Lifestyle", "Libraries Used"})

    add_section_heading("CHAPTER 5 MRI MODEL")
    add_blocks(resnet_detail_blocks, skip_titles={"3. Libraries Used and Why"})

    add_section_heading("CHAPTER 6 BRAIN MRI FILTER")
    add_blocks(filter_detail_blocks, skip_titles={"Brain MRI Filter Documentation"})

    add_section_heading("CHAPTER 7 COMBINED PREPROCESSING")
    for paragraph in [
        "The workflow in this project uses separate preprocessing paths for the structured-data branch and the MRI branch, and both paths are prepared before their respective models are used. On the structured-data side, the voice pipeline first loads the uploaded WAV file, converts stereo audio to mono when needed, converts sample values into float format, removes invalid values, subtracts the mean, resamples the signal to 16 kHz, applies a 60 Hz high-pass filter, applies Wiener denoising, reduces the estimated noise floor, normalizes the peak amplitude, trims the signal to the voiced region, and rejects very short samples. After that, the pipeline frames the audio and extracts acoustic values such as CTP_F0 SD(st), CTP_Intensity SD(dB), CTP_DPI(ms), CTP_RST(-/s), CTP_EST, CTP_Voiced Rate(1/s), CTP_Hesitation Ratio, and CTP_Energy Mean(Pa^2·s). If a transcript is available, the system tokenizes the text and derives the language-based CTP features from the transcript, and then age, sex, and MMSE are added to the combined feature set before prediction.",
        "For the XGBoost-based structured models, the project code converts the selected columns into numeric form, strips extra spaces from column names, removes identifier and target-only fields, and then applies median imputation and feature scaling inside the model pipeline before classification. In the Xunfei feature-selection pipeline, the columns ad, id, CTP_MFCC, and CTP_TF-IDF are removed before feature ranking, and the ranked subsets are evaluated through the same preprocessing pipeline. In the lifestyle training notebook, the dataset is split into feature and target columns, numerical features use median imputation with scaling, categorical features use most-frequent imputation with one-hot encoding, and the transformed values are passed into XGBoost for training.",
        "For the MRI branch, the ResNet50 training workflow reads MRI images from the four class folders, converts each image from BGR to RGB, resizes it to 128 x 128, stores it as a NumPy array, and balances the dataset to the target class count before the train-test split. In the MRI filter documentation, every candidate MRI image is loaded, converted to RGB, resized to 224 x 224, converted to float32, and prepared before deep feature extraction and heuristic scoring. In this way, the structured-data branch and the MRI branch are both preprocessed first, and each branch is then passed to its own model inside the multi-stage diagnostic framework.",
    ]:
        body_parts.append(paragraph_xml(paragraph))

    body_parts.append(
        "<w:sectPr>"
        "<w:pgSz w:w=\"11906\" w:h=\"16838\"/>"
        "<w:pgMar w:top=\"1440\" w:right=\"1440\" w:bottom=\"1440\" w:left=\"1440\" "
        "w:header=\"708\" w:footer=\"708\" w:gutter=\"0\"/>"
        "</w:sectPr>"
    )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas" '
        'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
        'xmlns:o="urn:schemas-microsoft-com:office:office" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
        'xmlns:v="urn:schemas-microsoft-com:vml" '
        'xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:w10="urn:schemas-microsoft-com:office:word" '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
        'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup" '
        'xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk" '
        'xmlns:wne="http://schemas.microsoft.com/office/word/2006/wordml" '
        'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
        'mc:Ignorable="w14 wp14">'
        "<w:body>"
        + "".join(body_parts)
        + "</w:body></w:document>"
    )

    rels_xml = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
    for rel_id, target, rel_type in relationships:
        rels_xml.append(f'<Relationship Id="{rel_id}" Type="{rel_type}" Target="{target}"/>')
    rels_xml.append("</Relationships>")

    return document_xml, "".join(rels_xml), media_files


def content_types_xml(media_files: dict[str, Path]) -> str:
    image_defaults = ""
    suffixes = {path.suffix.lower() for path in media_files.values()}
    if ".png" in suffixes:
        image_defaults += '<Default Extension="png" ContentType="image/png"/>'
    if ".jpg" in suffixes or ".jpeg" in suffixes:
        image_defaults += '<Default Extension="jpg" ContentType="image/jpeg"/><Default Extension="jpeg" ContentType="image/jpeg"/>'
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f"{image_defaults}"
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        "</Types>"
    )


def package_rels_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
        "</Relationships>"
    )


def styles_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:pPr><w:jc w:val="both"/><w:spacing w:line="360" w:lineRule="auto" w:after="120"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="24"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:pPr><w:jc w:val="center"/><w:spacing w:before="600" w:after="240"/></w:pPr><w:rPr><w:b/><w:sz w:val="34"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:spacing w:before="360" w:after="160"/><w:jc w:val="center"/></w:pPr><w:rPr><w:b/><w:sz w:val="30"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:spacing w:before="220" w:after="100"/></w:pPr><w:rPr><w:b/><w:sz w:val="27"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:spacing w:before="160" w:after="80"/></w:pPr><w:rPr><w:b/><w:sz w:val="25"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Code"><w:name w:val="Code"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="40"/></w:pPr><w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New"/><w:sz w:val="18"/></w:rPr></w:style>'
        "</w:styles>"
    )


def settings_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:zoom w:percent=\"100\"/>"
        "</w:settings>"
    )


def app_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        "<Application>Codex</Application>"
        "</Properties>"
    )


def core_xml() -> str:
    created = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        '<dc:title>Multi-Stage Diagnostic Framework Using Lifestyle, Voice, and MRI Data</dc:title>'
        "<dc:creator>Codex</dc:creator>"
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{created}</dcterms:created>'
        f'<dcterms:modified xsi:type="dcterms:W3CDTF">{created}</dcterms:modified>'
        "</cp:coreProperties>"
    )


def write_docx() -> None:
    document_xml, rels_xml, media_files = build_docx_document()
    with zipfile.ZipFile(DOCX_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types_xml(media_files))
        archive.writestr("_rels/.rels", package_rels_xml())
        archive.writestr("docProps/app.xml", app_xml())
        archive.writestr("docProps/core.xml", core_xml())
        archive.writestr("word/document.xml", document_xml)
        archive.writestr("word/_rels/document.xml.rels", rels_xml)
        archive.writestr("word/styles.xml", styles_xml())
        archive.writestr("word/settings.xml", settings_xml())
        for media_name, source_path in media_files.items():
            archive.write(source_path, f"word/media/{media_name}")


def main() -> None:
    clean_output_dir()
    html_text = build_html()
    HTML_PATH.write_text(html_text, encoding="utf-8")
    write_docx()
    if not DOCX_PATH.exists():
        raise FileNotFoundError(f"Expected output file was not created: {DOCX_PATH}")
    print(DOCX_PATH)


if __name__ == "__main__":
    main()
