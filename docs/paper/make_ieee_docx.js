// Builds an IEEE two-column (A4) Word file from a paper written in Markdown.
// Usage, from the repo root in PowerShell (once: npm install docx --prefix docs/paper/.tools):
//   $env:NODE_PATH="docs/paper/.tools/node_modules"
//   node docs/paper/make_ieee_docx.js docs/paper/paper_final.md out.docx [paper_folder] [emails.txt]
// paper_folder replaces @PAPER@ in image paths (folder with Fig1_system_architecture.png); emails.txt (optional,
// kept outside the repo) replaces the @EMAILS@ line. Open the result in Word and Save As PDF.
// Markdown understood: # title, **authors**, *affiliation*, ***Abstract*—...**, ## / ### headings, paragraphs,
// "1. " lists, | tables |, **TABLE N. caption**, ![..](image), *Fig. N. caption*, $$ equation (n) $$, [n] references,
// inline **bold**, *italic*, x^{sup}; in equations a_b is a subscript.
const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  SectionType, BorderStyle, TabStopType } = require("docx");

const [mdPath, outPath, paperDir = "", emailsFile = ""] = process.argv.slice(2);
const repo = path.resolve(path.dirname(mdPath), "..", "..");
let md = fs.readFileSync(mdPath, "utf8").replace(/\r\n/g, "\n").replace(/<!--[\s\S]*?-->/g, "");
const cut = md.indexOf("## Not in the 6-page version");
if (cut > 0) md = md.slice(0, cut);
md = md.replace(/@REPO@/g, repo.replace(/\\/g, "/")).replace(/@PAPER@/g, paperDir.replace(/\\/g, "/"));
const emails = emailsFile && fs.existsSync(emailsFile) ? fs.readFileSync(emailsFile, "utf8").trim().split(/\r?\n/) : [];

const FONT = "Times New Roman";
const mm = (x) => Math.round(x * 56.6929);
// IEEE A4: top 19 mm, bottom 43 mm, left / right 14.32 mm, column gap 4.22 mm
const PAGE = { size: { width: 11906, height: 16838 }, margin: { top: mm(19), bottom: mm(43), left: mm(14.32), right: mm(14.32) } };
const COL_W = Math.floor((11906 - 2 * mm(14.32) - mm(4.22)) / 2);

function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*\s][^*]*\*|\^\{[^}]+\}|`[^`]+`)/g;
  let last = 0, m;
  const push = (t, extra = {}) => out.push(new TextRun({ text: t.replace(/\\\|/g, "|"), font: FONT, ...base, ...extra }));
  while ((m = re.exec(text))) {
    if (m.index > last) push(text.slice(last, m.index));
    const t = m[0];
    if (t.startsWith("***")) push(t.slice(3, -3), { bold: true, italics: true });
    else if (t.startsWith("**")) push(t.slice(2, -2), { bold: true });
    else if (t.startsWith("^{")) push(t.slice(2, -1), { superScript: true });
    else if (t.startsWith("`")) push(t.slice(1, -1), { font: "Courier New" });
    else push(t.slice(1, -1), { italics: true });
    last = m.index + t.length;
  }
  if (last < text.length) push(text.slice(last));
  return out;
}

function eqRuns(text) {          // italic variables, a_b -> subscript
  const out = [];
  for (const tok of text.split(/(\s+|[=+·()−-])/)) {
    if (!tok) continue;
    const m = tok.match(/^([A-Za-z]+)_([A-Za-z]+)$/);
    if (m) {
      out.push(new TextRun({ text: m[1], font: FONT, size: 20, italics: true }));
      out.push(new TextRun({ text: m[2], font: FONT, size: 20, subScript: true }));
    } else out.push(new TextRun({ text: tok, font: FONT, size: 20, italics: /^[a-z]$/.test(tok) }));
  }
  return out;
}

function pngSize(file) { const b = fs.readFileSync(file); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }

const blocks = md.split(/\n\s*\n/).map((b) => b.trim()).filter((b) => b && b !== "---");
const head = [], body = [];
let inBody = false;

for (const blk of blocks) {
  const lines = blk.split("\n");
  const joined = lines.map((l) => l.trim()).join(" ");

  if (blk.startsWith("# ")) {
    head.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: blk.slice(2).trim(), font: FONT, size: 48 })] }));
    continue;
  }
  if (!inBody && !blk.startsWith("***")) {                 // author block
    for (const l of lines) {
      const t = l.trim();
      if (!t) continue;
      if (t === "@EMAILS@") {
        for (const e of emails) head.push(new Paragraph({ alignment: AlignmentType.CENTER, children: runs(e, { size: 18 }) }));
      } else if (t.startsWith("**")) head.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 },
        children: runs(t.replace(/^\*\*|\*\*$/g, ""), { size: 22 }) }));
      else head.push(new Paragraph({ alignment: AlignmentType.CENTER, children: runs(t.replace(/^\*|\*$/g, ""), { size: 20, italics: true }) }));
    }
    continue;
  }
  inBody = true;

  if (blk.startsWith("***")) {                              // abstract / keywords
    const m = joined.match(/^\*\*\*([^*]+)\*([—-])(.*)\*\*$/);
    body.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 },
      children: [new TextRun({ text: m[1] + "—", bold: true, italics: true, font: FONT, size: 18 }),
                 ...runs(m[3].trim(), { bold: true, size: 18 })] }));
    continue;
  }
  if (blk.startsWith("## ")) {
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80 },
      children: [new TextRun({ text: blk.slice(3).trim().toUpperCase(), font: FONT, size: 20 })] }));
    continue;
  }
  if (blk.startsWith("### ")) {
    body.push(new Paragraph({ keepNext: true, spacing: { before: 100, after: 40 },
      children: [new TextRun({ text: blk.slice(4).trim(), font: FONT, size: 20, italics: true })] }));
    continue;
  }
  if (blk.startsWith("**TABLE")) {
    const m = joined.replace(/\*\*/g, "").match(/^(TABLE [IVX]+)\.\s*(.*)$/);
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 100 },
      children: [new TextRun({ text: m[1], font: FONT, size: 16 })] }));
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { after: 60 },
      children: [new TextRun({ text: m[2].toUpperCase(), font: FONT, size: 16 })] }));
    continue;
  }
  if (lines[0].trim().startsWith("|")) {
    const rows = lines.filter((l) => !/^\|\s*-/.test(l.trim()))
      .map((l) => l.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((c) => c.trim()));
    const n = rows[0].length;
    const first = Math.round(COL_W * (n === 3 ? (rows[0][1] === "Name" ? 0.12 : 0.46) : n > 4 ? 0.38 : 0.46));
    let widths;
    if (n === 3 && rows[0][1] === "Name") widths = [first, Math.round(COL_W * 0.33), 0];
    else widths = [first, ...Array(n - 1).fill(Math.floor((COL_W - first) / (n - 1)))];
    widths[n - 1] += COL_W - widths.reduce((a, b) => a + b, 0);
    const line = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
    const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
    body.push(new Table({
      width: { size: COL_W, type: WidthType.DXA }, columnWidths: widths,
      borders: { top: line, bottom: line, left: none, right: none, insideHorizontal: none, insideVertical: none },
      rows: rows.map((r, i) => new TableRow({ tableHeader: i === 0, cantSplit: true, children: r.map((c, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA }, margins: { top: 15, bottom: 15, left: 45, right: 45 },
        borders: i === 0 ? { bottom: line, top: line, left: none, right: none }
                         : { top: none, bottom: i === rows.length - 1 ? line : none, left: none, right: none },
        children: [new Paragraph({ alignment: j === 0 || (n === 3 && rows[0][1] === "Name") ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: runs(c, { size: 15, bold: i === 0 || undefined }) })],
      })) })),
    }));
    body.push(new Paragraph({ spacing: { after: 40 }, children: [] }));
    continue;
  }
  const img = blk.match(/^!\[[^\]]*\]\(([^)]+)\)/);
  if (img) {
    const file = path.resolve(path.dirname(mdPath), img[1]);
    const { w, h } = pngSize(file);
    const maxW = COL_W / 15 - 4, maxH = h > 1.15 * w ? 330 : 300;
    const s = Math.min(maxW / w, maxH / h);
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 80 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: Math.round(w * s), height: Math.round(h * s) } })] }));
    continue;
  }
  if (blk.startsWith("*Fig.")) {
    body.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 }, children: runs(joined.replace(/^\*|\*$/g, ""), { size: 16 }) }));
    continue;
  }
  if (blk.startsWith("$$")) {                               // display equation, number at the right margin
    const m = joined.replace(/^\$\$|\$\$$/g, "").trim().match(/^(.*)\((\d+)\)$/);
    body.push(new Paragraph({ tabStops: [{ type: TabStopType.CENTER, position: Math.round(COL_W / 2) }, { type: TabStopType.RIGHT, position: COL_W }],
      spacing: { before: 60, after: 60 },
      children: [new TextRun({ text: "\t", font: FONT }), ...eqRuns(m[1].trim()), new TextRun({ text: `\t(${m[2]})`, font: FONT, size: 20 })] }));
    continue;
  }
  if (/^\d+\.\s/.test(lines[0].trim())) {
    const items = blk.split(/\n(?=\d+\.\s)/).map((x) => x.split("\n").map((l) => l.trim()).join(" "));
    for (const it of items) body.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { left: 240, hanging: 240 },
      spacing: { after: 30 }, children: runs(it, { size: 20 }) }));
    continue;
  }
  if (/^\[\d+\]/.test(blk)) {
    body.push(new Paragraph({ alignment: AlignmentType.LEFT, indent: { left: 360, hanging: 360 }, spacing: { after: 20 },
      children: runs(joined, { size: 16 }) }));
    continue;
  }
  body.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 202 }, spacing: { after: 30 },
    children: runs(joined, { size: 20 }) }));
}

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 20 } } } },
  sections: [
    { properties: { page: PAGE }, children: head.concat([new Paragraph({ spacing: { after: 160 }, children: [] })]) },
    { properties: { page: PAGE, type: SectionType.CONTINUOUS, column: { count: 2, space: mm(4.22), equalWidth: true } }, children: body },
  ],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(outPath, buf); console.log("written", outPath); });
