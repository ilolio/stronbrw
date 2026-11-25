export interface LabelInfo {
  id: number;
  name: string;
  ja: string;
  color: string;
}

// Order must match label_list in the model's inference.yml.
const LABELS: Array<[string, string]> = [
  ["paragraph_title", "段落タイトル"],
  ["image", "画像"],
  ["text", "テキスト"],
  ["number", "ページ番号"],
  ["abstract", "要旨"],
  ["content", "目次"],
  ["figure_title", "図タイトル"],
  ["formula", "数式"],
  ["table", "表"],
  ["table_title", "表タイトル"],
  ["reference", "参考文献"],
  ["doc_title", "文書タイトル"],
  ["footnote", "脚注"],
  ["header", "ヘッダー"],
  ["algorithm", "アルゴリズム"],
  ["footer", "フッター"],
  ["seal", "印章"],
  ["chart_title", "グラフタイトル"],
  ["chart", "グラフ"],
  ["formula_number", "数式番号"],
  ["header_image", "ヘッダー画像"],
  ["footer_image", "フッター画像"],
  ["aside_text", "傍注テキスト"],
];

export const labels: LabelInfo[] = LABELS.map(([name, ja], id) => ({
  id,
  name,
  ja,
  // Golden-angle hue spacing keeps neighbouring class ids visually distinct.
  color: `hsl(${Math.round((id * 137.508) % 360)} 75% 42%)`,
}));

export function labelOf(classId: number): LabelInfo {
  const info = labels[classId];
  if (!info) throw new Error(`Unknown class id ${classId} (model has ${labels.length} classes)`);
  return info;
}
