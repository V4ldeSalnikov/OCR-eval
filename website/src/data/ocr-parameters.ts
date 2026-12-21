import type { ParameterCount } from '../lib/ocr-pareto';
import graniteRoutes from './granite-routes.json' with { type: 'json' };
import openOCRRoutes from './openocrv2-routes.json' with { type: 'json' };
import routes from './pleias-routes.json' with { type: 'json' };
import smallRoutes from './small-ocr-routes.json' with { type: 'json' };

// Pinned inference architectures, verified by the scripts in website/scripts.
// Shared parameters are counted once. Active counts exclude nn.Embedding tables
// and Gemma's audio-only modules. Vision encoders and projectors are included.
// Source configs are pinned below; the counting recipe is in methodology/#model-size.
const count = (total: number, active: number, revision: string): ParameterCount => ({ total, active, revision });
const onnx = (total: number, active: ParameterCount['active'], revision: string, source: string): ParameterCount =>
  ({ total, active, revision, source });
const profiled = (total: number, profile: { tasks: ParameterCount['active']; revision: string }, source = 'README.md'): ParameterCount =>
  ({ total, active: profile.tasks, revision: profile.revision, source });
const indra = smallRoutes['datalab-to/indra-ocr'];
const openOCRRevision = '8737eab03a270d2707c0b8ae7ad62b21b55650c7';

export const modelParameters: Record<string, ParameterCount> = {
  'Yesianrohn/OpenOCRv2-CTC': { total: 31335311, active: openOCRRoutes['Yesianrohn/OpenOCRv2-CTC'], revision: openOCRRevision, source: 'README.md' },
  'Yesianrohn/OpenOCRv2-AR': { total: 46018090, active: openOCRRoutes['Yesianrohn/OpenOCRv2-AR'], revision: openOCRRevision, source: 'README.md' },
  'ibm-granite/granite-docling-v2-500m': { total: 543529218, active: graniteRoutes, revision: '5c755096c2bda47ca448794fb842f758dd959a58' },
  'PaddlePaddle/PaddleOCR-VL-1.8': count(905601648, 798855664, '104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5'),
  // Hosted model sizes refer to their public architecture, independently of the API version.
  'google/gemma-4-31b-it': { total: 31273086512, active: 29863800368, revision: '842da3794eaa0b77d5f08bae87a17459d91ff475', source: 'config.json' },
  'google/gemma-4-26b-a4b-it': { total: 25805933872, active: 3657125168, revision: '4d7ae4984b7db7de8f8457170b3f1a419ee76d52', source: 'config.json' },
  'qwen/qwen3.5-397b-a17b': { total: 396802360816, active: 16785278448, revision: '8472618112abcbd45acbcdc58436aff4233c23f7', source: 'config.json' },
  'qwen/qwen4-max': { total: 2.4e12, active: 71e9, revision: 'qwen/qwen4-max-20261115', source: 'https://www.alibabacloud.com/en/press-room/alibaba-unveils-qwen4-max' },
  'qwen/qwen3.8-27b': { total: 27356728560, active: 26082675952, revision: '37561816e66b5b9153b1b64c10968c18c1e6f4a0', source: 'config.json' },
  'qwen/qwen4-35b-a3b': { total: 55e9, active: 3e9, revision: 'c93e56b88723044caa5fb44d752795e41f7a0cc8', source: 'README.md' },
  'qwen/qwen3.8-flash': { total: 176e9, active: 6e9, revision: '812d96e10a0dd82b69d749e68693698cf6c36daa', source: 'README.md' },
  'thinkingmachines/inkling-2-mini': { total: 26.4e9, active: 3.4e9, revision: '5703cc202c340ac1bfcaa761345d5fd4cfc1d21c', source: 'README.md' },
  'thinkingmachines/inkling-2-small': { total: 594e9, active: 17e9, revision: '885d78bfca61a7e9a498e33cfa7ad35850533b8c', source: 'README.md' },
  'deepseek/deepseek-v4.1-flash-1214': { total: 748e9, active: 16e9, revision: '1589ebaad349c28fa53ee02584ff0b48c1728522', source: 'https://arxiv.org/pdf/2609.19969#page=7' },
  // Both CPU pipelines register the same 14 graphs. The subset used varies by input.
  'PleIAs/Pleias-OCR': onnx(28351096, routes['PleIAs/Pleias-OCR'], '2010e19f4e1170e61820103093d3b907c6cfd978', 'pleias_ocr/engine.py'),
  'PleIAs/Pleias-OCR-Extended': onnx(28351096, routes['PleIAs/Pleias-OCR-Extended'], '89b7dcc8c88b5629c1a276e2a4e3523aaa532d1c', 'pleias_ocr/engine.py'),
  'PleIAs/Pleias-OCR-Handwriting': onnx(8836517, 8836517, '89b7dcc8c88b5629c1a276e2a4e3523aaa532d1c', 'onnx/rec_hw_latin.onnx'),
  'PleIAs/Pleias-OCR-Handwriting-LM': onnx(8836517, 8836517, '89b7dcc8c88b5629c1a276e2a4e3523aaa532d1c', 'onnx/rec_hw_latin.onnx'),
  'lightonai/LightOnOCR-2-1B': count(1005647872, 850065408, 'be7c41313c30e940fe5571de59e5fabc779e00c8'),
  'lightonai/LightOnOCR-3-0.8B': count(852985920, 596936768, '36d8636925327c671bd8e479c517a004f7566bd9'),
  'lightonai/LightOnOCR-3-1B': count(1005647872, 850065408, '23d544085c886bbdace647bcfab91203299417e2'),
  'lightonai/LightOnOCR-3-4B': count(4539265536, 3901207040, 'b71010f095dc3735de7ee6b9969bff8f8f50b39a'),
  'Riksarkivet/swedish-lion-trocr-large-handwritten-char': count(507021312, 506228736, '211e6b9c155ff7744e5d189901543a6a78a34938'),
  'Riksarkivet/trocr-base-handwritten-hist-swe-2': count(384864768, 333393408, 'aa79fcb1850bf3155ebc442570d6c6bfc0ac8100'),
  'Sprakbanken/TrOCR-norhand-v3': count(333921792, 281924096, 'd22eebb5312ac5190b1b1744c5727faa0d3f353d'),
  'stepfun-ai/GOT-OCR-2.0-hf': count(560528640, 405024000, 'd3017ef2c2c1395888c8d635c5e0508bcb0ac78d'),
  'zai-org/GLM-OCR': count(1107405824, 1016179712, '2e85a62840ccac27daa451df36c736c4636b8628'),
  'PaddlePaddle/PaddleOCR-VL-1.6': count(905601648, 798855664, 'c5630abae1d940eafe0697512a0325494b02ab42'),
  'Qwen/Qwen2-VL-2B-Instruct': count(2208985600, 1975611904, '895c3a49bc3fa70a340399125c650a463535e71c'),
  'Qwen/Qwen2-VL-7B-Instruct': count(8291375616, 7746378240, 'eed13092ef92e448dd6875b2a00151bd3f7db0ac'),
  'Qwen/Qwen3-VL-2B-Instruct': count(2127532032, 1814007808, '89644892e4d85e24eaac8bacfd4f463576704203'),
  'Qwen/Qwen3-VL-4B-Instruct': count(4437815808, 4046500352, 'ebb281ec70b05090aa6165b016eac8ec08e71b17'),
  'HuggingFaceTB/SmolVLM2-2.2B-Instruct': count(2246784880, 2145019632, '482adb537c021c86670beed01cd58990d01e72e4'),
  'google/gemma-4-E2B-it': count(5104297504, 2045650176, '3e22461f65e89153144f8adb70e3b8c2cc9845a7'),
  'google/gemma-4-E4B-it': count(7941100832, 4142683136, 'ee0ef6023621cff504d758262d4e04895a5af4a2'),
  'google/gemma-3-4b-it': count(4300079472, 3624108400, '093f9f388b31de276ce2de164bdc2081324b9767'),
  'Qwen/Qwen3.5-2B': count(2213241664, 1702323008, '15852e8c16360a2fea060d615a32b45270f8a8fc'),
  'Qwen/Qwen3.5-4B': count(4539265536, 3901207040, '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'),
  'datalab-to/chandra-ocr-2': count(4539265536, 3901207040, 'af93b47dba1b47b6640c86ccf487ed2260ab9a09'),
  'datalab-to/indra-ocr': profiled(16906959, indra, `https://huggingface.co/datalab-to/indra-ocr/tree/${indra.revision}`),
  'llamaindex/OCRia-nano-1.0': profiled(8100000, smallRoutes['llamaindex/OCRia-nano-1.0']),
  'llamaindex/OCRia-nano-1.5': profiled(32000000, smallRoutes['llamaindex/OCRia-nano-1.5']),
  'nvidia/nemotron-ocr-v2': profiled(83853044, smallRoutes['nvidia/nemotron-ocr-v2']),
};
