// Archived v1 membership matches public/results.json. The website uses allBenchmarks.
const danish = [
  'line-recognition/danish-typewritten', 'line-recognition/modern-danish',
  'line-recognition/historical-danish', 'page-transcription/modern-danish',
  'page-transcription/historical-danish', 'page-transcription/oj4ocrmt-danish',
];
const norwegian = ['line-recognition/norhand', 'page-transcription/nasjonalt-vitenarkiv'];
const swedish = ['line-recognition/riksarkivet-ood', 'line-recognition/swedish-fraktur', 'page-transcription/oj4ocrmt-swedish'];
const faroese = ['page-transcription/faroese-modern-print', 'page-transcription/faroese-historical-print'];

export const benchmarks = [
  { id: 'scandinavian', name: 'Scandinavian OCR', version: 'v1', languages: ['da', 'no', 'sv'],
    description: 'Archival handwriting, newspapers and modern documents in Danish, Norwegian and Swedish.',
    sampleIds: [...danish, ...norwegian, ...swedish] },
  { id: 'danish', name: 'Danish OCR', version: 'v1', languages: ['da'],
    description: 'Council minutes, contemporary handwriting, diplomatic reports and EU documents.', sampleIds: danish },
  { id: 'norwegian', name: 'Norwegian OCR', version: 'v1', languages: ['no'],
    description: 'Historical handwritten letters and diaries, alongside modern research documents.', sampleIds: norwegian },
  { id: 'swedish', name: 'Swedish OCR', version: 'v1', languages: ['sv'],
    description: 'Archival handwriting, blackletter newspapers and modern EU documents.', sampleIds: swedish },
];

// Keep the archived v1 task lists intact when expanding the live benchmarks.
export const allBenchmarks = benchmarks.map(benchmark =>
  ['scandinavian', 'danish'].includes(benchmark.id) ? {
    ...benchmark, version: 'v2',
    languages: benchmark.id === 'scandinavian' ? [...benchmark.languages, 'fo'] : benchmark.languages,
    description: benchmark.id === 'danish'
      ? 'Council minutes, contemporary handwriting, diplomatic reports, Fraktur books and EU documents.'
      : 'Archival handwriting, Fraktur books, periodicals and modern documents in Danish, Norwegian, Swedish and Faroese.',
    sampleIds: [...danish, 'page-transcription/danish-fraktur',
      ...(benchmark.id === 'scandinavian' ? [...norwegian, ...swedish, ...faroese] : [])],
  } : benchmark).concat([{
    id: 'faroese', name: 'Faroese OCR', version: 'v1', languages: ['fo'],
    description: 'Full pages from modern research articles and historical Faroese periodicals.',
    sampleIds: faroese,
  }]);

export const inputName = (task: string) => task === 'line-recognition' ? 'Cropped text line' : 'Whole document page';
export const inputDescription = (task: string) => task === 'line-recognition'
  ? 'The model reads an image cropped to one line of text.'
  : 'The model reads an entire page and returns its text in reading order.';
