import type { PDFDocumentProxy } from "pdfjs-dist";

const MAX_SIDE = 2000;

export async function openPdf(data: ArrayBuffer): Promise<PDFDocumentProxy> {
  // Loaded lazily so image-only use does not download pdf.js.
  const pdfjs = await import("pdfjs-dist");
  pdfjs.GlobalWorkerOptions.workerSrc = new URL("pdfjs-dist/build/pdf.worker.min.mjs", import.meta.url).toString();
  return pdfjs.getDocument({ data }).promise;
}

export async function renderPdfPage(doc: PDFDocumentProxy, pageNumber: number): Promise<ImageBitmap> {
  const page = await doc.getPage(pageNumber);
  const base = page.getViewport({ scale: 1 });
  const viewport = page.getViewport({ scale: MAX_SIDE / Math.max(base.width, base.height) });
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(viewport.width);
  canvas.height = Math.round(viewport.height);
  await page.render({ canvas, viewport }).promise;
  return createImageBitmap(canvas);
}
