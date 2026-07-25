import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const analysisRoot = process.argv[2];
if (!analysisRoot) throw new Error("Usage: node build_aid_frequency_gain_workbook.mjs <analysis-root>");
const dataDir = path.join(analysisRoot, "data");
const outputPath = path.join(dataDir, "frequency_gain_results.xlsx");
const previewDir = path.join(analysisRoot, "workbook_previews");

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (char === '"') quoted = false;
      else field += char;
    } else if (char === '"') quoted = true;
    else if (char === ",") {
      row.push(field);
      field = "";
    } else if (char === "\n") {
      row.push(field.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      field = "";
    } else field += char;
  }
  if (field.length || row.length) {
    row.push(field.replace(/\r$/, ""));
    rows.push(row);
  }
  return rows.filter((item) => item.some((value) => value !== ""));
}

function coerce(value) {
  if (value === "") return null;
  if (/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(value)) return Number(value);
  return value;
}

async function readCsv(name) {
  const text = await fs.readFile(path.join(dataDir, name), "utf8");
  return parseCsv(text.replace(/^\uFEFF/, "")).map((row, index) =>
    index === 0 ? row : row.map(coerce),
  );
}

function columnName(index) {
  let value = index + 1;
  let result = "";
  while (value > 0) {
    value -= 1;
    result = String.fromCharCode(65 + (value % 26)) + result;
    value = Math.floor(value / 26);
  }
  return result;
}

function styleDataSheet(sheet, matrix, tableName) {
  const rows = matrix.length;
  const cols = matrix[0].length;
  const lastColumn = columnName(cols - 1);
  const used = sheet.getRange(`A1:${lastColumn}${rows}`);
  used.format.font = { name: "Arial", size: 9, color: "#202124" };
  used.format.verticalAlignment = "center";
  const header = sheet.getRange(`A1:${lastColumn}1`);
  header.format = {
    fill: "#1F5B61",
    font: { name: "Arial", size: 9, bold: true, color: "#FFFFFF" },
    wrapText: true,
    verticalAlignment: "center",
    horizontalAlignment: "center",
    borders: { preset: "outside", style: "thin", color: "#17464B" },
  };
  header.format.rowHeight = 32;
  used.format.autofitColumns();
  used.format.autofitRows();
  sheet.freezePanes.freezeRows(1);
  sheet.showGridLines = false;
  const table = sheet.tables.add(`A1:${lastColumn}${rows}`, true, tableName);
  table.style = "TableStyleMedium4";

  const headers = matrix[0];
  headers.forEach((name, index) => {
    const col = columnName(index);
    const range = rows > 1 ? sheet.getRange(`${col}2:${col}${rows}`) : null;
    if (!range) return;
    const lower = String(name).toLowerCase();
    if (lower.includes("ratio") || lower.includes("proportion")) range.format.numberFormat = "0.00%";
    else if (lower.includes("psnr") || lower === "statistic" || lower === "effect_size") range.format.numberFormat = "0.0000";
    else if (lower.includes("ssim")) range.format.numberFormat = "0.000000";
    else if (lower.includes("mae") || lower.includes("reduction") || lower.includes("sobel")) range.format.numberFormat = "0.000000";
    else if (lower.includes("p_value") || lower.endsWith("_p")) range.format.numberFormat = "0.000000";
    if (lower.includes("path") || lower === "sha256") range.format.columnWidth = 34;
    else if (lower === "filename" || lower === "class_name") range.format.columnWidth = 22;
    else range.format.columnWidth = Math.min(18, Math.max(11, String(name).length + 2));
  });
  return { rows, cols, lastColumn };
}

const groupSummary = await readCsv("group_summary.csv");
const statistics = await readCsv("statistics.csv");
const crosstab = await readCsv("frequency_gain_crosstab.csv");
const classSummary = await readCsv("class_summary.csv");
const perImage = await readCsv("per_image_metrics.csv");
const selectedSamples = await readCsv("selected_samples.csv");
const protocol = JSON.parse(await fs.readFile(path.join(dataDir, "metric_protocol.json"), "utf8"));

const workbook = Workbook.create();
const overview = workbook.worksheets.add("Overview");
overview.showGridLines = false;
overview.mergeCells("A1:J1");
overview.getRange("A1").values = [["AID Frequency-Gain Analysis: Ours6 vs MambaIR"]];
overview.getRange("A1:J1").format = {
  fill: "#17464B",
  font: { name: "Arial", size: 16, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "left",
  verticalAlignment: "center",
};
overview.getRange("A1:J1").format.rowHeight = 34;
overview.getRange("A3:J3").values = [[
  "Group", "Count", "MambaIR PSNR", "Ours6 PSNR", "Delta PSNR", "CI Low", "CI High",
  "Positive Ratio", "Grad Reduction", "HF Reduction",
]];
const groupHeader = groupSummary[0];
const groupObjects = groupSummary.slice(1).map((row) => Object.fromEntries(groupHeader.map((key, i) => [key, row[i]])));
const frequencyRows = groupObjects.filter((row) => row.group_type === "frequency");
overview.getRange(`A4:J${3 + frequencyRows.length}`).values = frequencyRows.map((row) => [
  row.group, row.count, row.mambair_psnr_mean, row.ours6_psnr_mean, row.delta_psnr_mean,
  row.delta_psnr_ci_low, row.delta_psnr_ci_high, row.positive_psnr_ratio,
  row.grad_reduction_mean, row.hf_reduction_mean,
]);
overview.getRange("A3:J3").format = {
  fill: "#1F5B61", font: { name: "Arial", size: 9, bold: true, color: "#FFFFFF" },
  wrapText: true, horizontalAlignment: "center", verticalAlignment: "center",
};
overview.getRange("A4:J7").format.font = { name: "Arial", size: 10, color: "#202124" };
overview.getRange("B4:B7").format.numberFormat = "#,##0";
overview.getRange("C4:G7").format.numberFormat = "0.0000";
overview.getRange("H4:H7").format.numberFormat = "0.0%";
overview.getRange("I4:J7").format.numberFormat = "0.000000";
overview.getRange("A9:E9").values = [["Statistical Test", "Statistic", "p-value", "df", "Effect Size"]];
overview.getRange("A9:E9").format = {
  fill: "#785B2E", font: { name: "Arial", size: 9, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
};
overview.getRange(`A10:E${8 + statistics.length}`).values = statistics.slice(1);
overview.getRange("B10:C12").format.numberFormat = "0.000000";
overview.getRange("E10:E12").format.numberFormat = "0.0000";
overview.mergeCells("A14:J14");
overview.getRange("A14").values = [[
  "Interpretation: Q groups are model-independent HR frequency groups; G groups are outcome-based diagnostic groups.",
]];
overview.getRange("A14:J14").format = {
  fill: "#E8F1F0", font: { name: "Arial", size: 10, italic: true, color: "#17464B" },
  wrapText: true,
};
overview.getRange("A14:J14").format.rowHeight = 32;
overview.getRange("A:J").format.columnWidth = 15;
overview.getRange("A:A").format.columnWidth = 28;
overview.freezePanes.freezeRows(3);

const sheets = [
  ["Group Summary", groupSummary, "GroupSummaryTable"],
  ["Statistics", statistics, "StatisticsTable"],
  ["QxG Crosstab", crosstab, "CrosstabTable"],
  ["Class Summary", classSummary, "ClassSummaryTable"],
  ["Per Image", perImage, "PerImageTable"],
  ["Selected Samples", selectedSamples, "SelectedSamplesTable"],
];
const renderSpecs = [{ name: "Overview", rows: 14, cols: 10 }];
for (const [name, matrix, tableName] of sheets) {
  const sheet = workbook.worksheets.add(name);
  sheet.getRangeByIndexes(0, 0, matrix.length, matrix[0].length).values = matrix;
  const spec = styleDataSheet(sheet, matrix, tableName);
  renderSpecs.push({ name, rows: Math.min(spec.rows, 30), cols: Math.min(spec.cols, 18) });
}

const protocolSheet = workbook.worksheets.add("Protocol");
const protocolRows = [["Parameter", "Value"]];
for (const [key, value] of Object.entries(protocol)) {
  protocolRows.push([key, typeof value === "object" ? JSON.stringify(value) : value]);
}
protocolSheet.getRangeByIndexes(0, 0, protocolRows.length, 2).values = protocolRows;
styleDataSheet(protocolSheet, protocolRows, "ProtocolTable");
protocolSheet.getRange("A:A").format.columnWidth = 32;
protocolSheet.getRange("B:B").format.columnWidth = 70;
protocolSheet.getRange("B1:B20").format.wrapText = true;
renderSpecs.push({ name: "Protocol", rows: protocolRows.length, cols: 2 });

await fs.mkdir(previewDir, { recursive: true });
for (const spec of renderSpecs) {
  const lastColumn = columnName(spec.cols - 1);
  const preview = await workbook.render({
    sheetName: spec.name,
    range: `A1:${lastColumn}${spec.rows}`,
    scale: 1,
    format: "png",
  });
  await fs.writeFile(
    path.join(previewDir, `${spec.name.toLowerCase().replaceAll(" ", "-")}.png`),
    new Uint8Array(await preview.arrayBuffer()),
  );
}

const inspect = await workbook.inspect({
  kind: "table",
  range: "Overview!A1:J14",
  include: "values,formulas",
  tableMaxRows: 20,
  tableMaxCols: 12,
});
console.log(inspect.ndjson);
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "final formula error scan",
});
console.log(errors.ndjson);

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
console.log(`Saved ${outputPath}`);
