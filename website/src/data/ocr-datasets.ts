// Source descriptions are based on the linked dataset cards; evaluation sizes come from catalog.json.
export const datasetDescriptions: Record<string, { name: string; shortName: string; description: string; reference: string; note?: string }> = {
  'norhand': {
    name: 'Norwegian handwriting (NorHand)',
    shortName: 'Historical handwriting',
    description: 'NorHand contains Norwegian letters and diaries from the 19th and early 20th centuries. The line images capture historical handwriting and spelling; the source release resizes each image to a height of 128 pixels.',
    reference: 'Transcribed text supplied with each line image.',
    note: 'TrOCR-norhand-v3 was fine-tuned on the NorHand family of datasets; its NorHand result is an in-domain comparison.',
  },
  'historical-danish': {
    name: 'Historical Danish handwriting',
    shortName: 'Historical handwriting',
    description: 'Handwritten city and parish council minutes from 1841–1939, published by Aarhus City Archives. The pages were segmented, transcribed and proofread by archive staff and volunteers.',
    reference: 'ALTO XML transcriptions. Line images are cropped from annotated boxes; page references join the annotated lines in source order.',
  },
  'modern-danish': {
    name: 'Modern Danish handwriting',
    shortName: 'Modern handwriting',
    description: 'Contemporary handwriting collected by the Danish National Archives in 2025. Volunteers copied passages from ePAROLE, mainly newspaper and magazine text from the 1990s.',
    reference: 'Proofread PAGE XML transcriptions. The line benchmark uses all 977 available lines; the page benchmark uses 100 selected pages.',
    note: 'Rectangular line crops can contain parts of neighbouring lines. This affects the line recognition task.',
  },
  'danish-typewritten': {
    name: 'Danish diplomatic reports',
    shortName: 'Diplomatic reports',
    description: 'Typewritten Danish diplomatic reports, distributed as the EHRI Danish typewritten line dataset. This collection tests recognition of archival typescript rather than handwriting.',
    reference: 'Line images paired with text, with source page identifiers and crop coordinates retained in the dataset.',
  },
  'riksarkivet-ood': {
    name: 'Swedish archival handwriting',
    shortName: 'Archival handwriting',
    description: 'Swedish archival text lines from the out-of-domain HTR evaluation release of Riksarkivet (the Swedish National Archives). The benchmark balances its sample across 19 archive and document source files.',
    reference: 'The transcription supplied with each line image in the source test split.',
  },
  'swedish-fraktur': {
    name: 'Swedish newspapers (Fraktur)',
    shortName: 'Historical newspapers',
    description: 'Swedish newspaper text in 19th-century blackletter type. Språkbanken produced the transcriptions, and the Swedish National Archives converted the material into line images.',
    reference: 'Transcribed text supplied with each line image, preserving historical spelling and characters.',
  },
  'danish-fraktur': {
    name: 'Danish books (Fraktur)',
    shortName: 'Fraktur books',
    description: 'Twenty complete pages: ten from Søren Kierkegaard’s Af en endnu Levendes Papirer (1838) and ten from Hans Christian Andersen’s Billedbog uden Billeder (1840). The Royal Danish Library digitised both books; Wikimedia Commons supplies the unaltered scans.',
    reference: 'Validated Danish Wikisource transcriptions, followed by Codex visual comparison of every selected scan. The frozen references preserve historical spelling, case, punctuation, visible word-division hyphens, page numbers and printer’s signatures.',
    note: 'All 20 pages form the complete Danish Fraktur task in the Danish and Scandinavian benchmarks. The additional comparison was performed by an AI assistant, not an independent human transcription team. The five initial models were selected by Swedish Fraktur CER; Swedish inputs are cropped lines, while this task evaluates whole pages.',
  },
  'oj4ocrmt-danish': {
    name: 'EU Official Journal · Danish',
    shortName: 'EU Official Journal',
    description: 'Danish pages from the 2023 Official Journal of the European Union, released in OJ4OCRMT. The benchmark uses the regular-page test subset, rendered at 300 dpi.',
    reference: 'Raw text extracted from the source PDF with pdftotext. These are digital page renderings with PDF-derived references, not manually transcribed scans.',
  },
  'oj4ocrmt-swedish': {
    name: 'EU Official Journal · Swedish',
    shortName: 'EU Official Journal',
    description: 'Swedish pages from the 2023 Official Journal of the European Union, released in OJ4OCRMT. The benchmark uses the regular-page test subset, rendered at 300 dpi.',
    reference: 'Raw text extracted from the source PDF with pdftotext. These are digital page renderings with PDF-derived references, not manually transcribed scans.',
  },
  'nasjonalt-vitenarkiv': {
    name: 'Norwegian research documents',
    shortName: 'Research documents',
    description: 'Modern Norwegian research documents from Nasjonalt vitenarkiv, the national research repository, including theses and reports. The benchmark selects pages across 19 configured Norwegian PDFs and renders them at 300 dpi.',
    reference: 'Text extracted directly from each PDF with PDFium. Extraction and reading order can differ from the visible page; references are not independent human transcriptions.',
  },
  'faroese-modern-print': {
    name: 'Modern Faroese print',
    shortName: 'Modern print',
    description: 'Three pages from each of eight articles in Fróðskaparrit (2025–2026), rendered from the journal PDFs at 300 dpi.',
    reference: 'Text extracted from the PDFs, including running headers and page numbers. Accents and spacing were restored where needed.',
  },
  'faroese-historical-print': {
    name: 'Historical Faroese print',
    shortName: 'Historical print',
    description: 'Scans of 19 pages from Dúgvan (1941) and four from Várskot (1904), collected by Annika Simonsen for FaroeseOCR.',
    reference: 'A native Faroese speaker proofread the source text. We aligned the transcriptions to the scanned pages and reviewed discrepancies.',
    note: 'Pleias-OCR helped flag discrepancies during reference preparation. Treat its score on this task as a pilot result.',
  },
};
export const languageNames: Record<string, string> = { da: 'Danish', no: 'Norwegian', sv: 'Swedish', fo: 'Faroese' };
