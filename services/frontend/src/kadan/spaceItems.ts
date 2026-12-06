import type { SpaceItem } from "./types.ts";

export type SpaceFilter = "all" | "page" | "slides" | "image" | "file";
export type SpaceSection = "items" | "pinned" | "trash";

/** The one "Show" filter. */
export const SPACE_FILTERS: { id: SpaceFilter; label: string }[] = [
  { id: "all", label: "Everything" },
  { id: "page", label: "Pages" },
  { id: "slides", label: "Slides" },
  { id: "image", label: "Images" },
  { id: "file", label: "Files" },
];

/** Folders first, then the most recently changed. */
export function sortItems(items: SpaceItem[]): SpaceItem[] {
  return [...items].sort((a, b) =>
    Number(b.type === "folder") - Number(a.type === "folder")
    || b.updated_at.localeCompare(a.updated_at)
    || a.id.localeCompare(b.id));
}

const matches = (item: SpaceItem, needle: string) =>
  !needle || `${item.title} ${item.filename ?? ""}`.toLowerCase().includes(needle);

/**
 * Whether the list leaves the current folder: a type filter, Pinned or a search lists
 * matches from every folder, and the heading says so.
 */
export function isFlat(section: SpaceSection, filter: SpaceFilter, query: string): boolean {
  return section !== "items" || filter !== "all" || !!query.trim();
}

/** The rows to show for a section, filter, search and folder. */
export function visibleItems(items: SpaceItem[], section: SpaceSection, filter: SpaceFilter, query: string, folderId: string | null): SpaceItem[] {
  const needle = query.trim().toLowerCase();
  const flat = isFlat(section, filter, query);
  return sortItems(items.filter((item) => {
    if (!flat && item.parent_id !== folderId) return false;
    if (section === "pinned" && !item.pinned) return false;
    if (section === "items" && filter !== "all" && item.type !== filter) return false;
    return matches(item, needle);
  }));
}

/** Trash rows, newest first, narrowed by the search. */
export function trashRows(trashed: SpaceItem[], query: string): SpaceItem[] {
  const needle = query.trim().toLowerCase();
  return sortItems(trashed.filter((item) => matches(item, needle)));
}

const FILTER_HEADING: Record<Exclude<SpaceFilter, "all">, string> = {
  page: "All pages",
  slides: "All slides",
  image: "All images",
  file: "All files",
};

/** The heading always names what is listed under it. */
export function spaceHeading(section: SpaceSection, filter: SpaceFilter, query: string, folder: SpaceItem | null): string {
  if (section === "trash") return "Trash";
  if (section === "pinned") return "Pinned";
  if (query.trim()) return "Search results";
  if (filter !== "all") return FILTER_HEADING[filter];
  return folder?.title ?? "Your items";
}

const FILTER_EMPTY: Record<Exclude<SpaceFilter, "all">, string> = {
  page: "No pages yet.",
  slides: "No slides yet.",
  image: "No images yet.",
  file: "No files yet.",
};

/** The empty line that matches the heading. */
export function spaceEmptyText(section: SpaceSection, filter: SpaceFilter, query: string, folder: SpaceItem | null): string {
  if (query.trim()) return `Nothing matches "${query.trim()}".`;
  if (section === "trash") return "Trash is empty.";
  if (section === "pinned") return "Pin items to keep them here.";
  if (filter !== "all") return FILTER_EMPTY[filter];
  if (folder) return "This folder is empty.";
  return "Pages, slides, images and files you or your agent save appear here.";
}

/** The item and everything inside it, parents before children. */
export function subtreeOf(items: SpaceItem[], root: SpaceItem): SpaceItem[] {
  const order = [root];
  const seen = new Set([root.id]);
  for (let index = 0; index < order.length; index++) {
    for (const item of items) {
      if (item.parent_id === order[index].id && !seen.has(item.id)) {
        seen.add(item.id);
        order.push(item);
      }
    }
  }
  return order;
}

export function childrenOf(items: SpaceItem[], parentId: string): SpaceItem[] {
  return sortItems(items.filter((item) => item.parent_id === parentId));
}

/** Folders from the top of Space down to the given folder. */
export function folderTrail(items: SpaceItem[], folderId: string | null): SpaceItem[] {
  const trail: SpaceItem[] = [];
  const seen = new Set<string>();
  let current = folderId ? items.find((item) => item.id === folderId) : undefined;
  while (current && !seen.has(current.id)) {
    seen.add(current.id);
    trail.unshift(current);
    current = current.parent_id ? items.find((item) => item.id === current!.parent_id) : undefined;
  }
  return trail;
}

/** Folders an item can move into: never itself or anything inside it. */
export function moveTargets(items: SpaceItem[], moving: SpaceItem): SpaceItem[] {
  const blocked = new Set([moving.id]);
  let grew = true;
  while (grew) {
    grew = false;
    for (const item of items) {
      if (item.parent_id && blocked.has(item.parent_id) && !blocked.has(item.id)) {
        blocked.add(item.id);
        grew = true;
      }
    }
  }
  return items
    .filter((item) => item.type === "folder" && !blocked.has(item.id))
    .sort((a, b) => a.title.localeCompare(b.title));
}

export function recentItems(items: SpaceItem[], count = 5): SpaceItem[] {
  return [...items]
    .filter((item) => item.type !== "folder")
    .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
    .slice(0, count);
}

export function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${value >= 10 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`;
}

/** "8:25 AM" today, "Yesterday", then a short date, like a file browser. */
export function itemDate(value: string, now = new Date()): string {
  const date = new Date(value);
  const days = Math.round(
    (new Date(now).setHours(0, 0, 0, 0) - new Date(date).setHours(0, 0, 0, 0)) / 86400000,
  );
  if (days === 0) return date.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  if (days === 1) return "Yesterday";
  return date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    ...(date.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }),
  });
}

/** "Edited today, 3:41 PM", "Edited yesterday" or "Edited Mar 4". */
export function editedLabel(value: string, now = new Date()): string {
  const date = itemDate(value, now);
  if (date === "Yesterday") return "Edited yesterday";
  if (/\d:\d\d/.test(date)) return `Edited today, ${date}`;
  return `Edited ${date}`;
}

/** When it was edited and its size, plus where the item lives when the list leaves its folder. */
export function itemMeta(item: SpaceItem, now = new Date(), place?: string): string {
  const parts = place ? [`In ${place}`, editedLabel(item.updated_at, now)] : [editedLabel(item.updated_at, now)];
  if (item.size_bytes !== null && item.type !== "folder") parts.push(formatSize(item.size_bytes));
  return parts.join(" · ");
}

/** The folder or page an item sits in, or "Your items" at the top. */
export function itemPlace(items: SpaceItem[], item: SpaceItem): string {
  return (item.parent_id && items.find((row) => row.id === item.parent_id)?.title) || "Your items";
}

const KIND_BY_EXTENSION: Record<string, string> = {
  pdf: "PDF document",
  doc: "Word document",
  docx: "Word document",
  odt: "Text document",
  rtf: "Text document",
  txt: "Text file",
  md: "Text file",
  csv: "Spreadsheet",
  xls: "Excel spreadsheet",
  xlsx: "Excel spreadsheet",
  ods: "Spreadsheet",
  ppt: "PowerPoint presentation",
  pptx: "PowerPoint presentation",
  odp: "Presentation",
  zip: "Zip archive",
  json: "Data file",
  html: "Web page",
  htm: "Web page",
};

const KIND_BY_MEDIA: Record<string, string> = {
  "application/pdf": "PDF document",
  "application/msword": "Word document",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "Word document",
  "application/vnd.ms-excel": "Excel spreadsheet",
  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "Excel spreadsheet",
  "application/vnd.ms-powerpoint": "PowerPoint presentation",
  "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PowerPoint presentation",
  "application/zip": "Zip archive",
  "application/json": "Data file",
  "text/csv": "Spreadsheet",
  "text/html": "Web page",
  "text/plain": "Text file",
  "text/markdown": "Text file",
};

/** A plain name for a file's type: "PDF document", "PNG image", "Audio". */
export function fileKind(item: Pick<SpaceItem, "media_type" | "filename">): string {
  const media = item.media_type?.split(";")[0].trim().toLowerCase() ?? "";
  const extension = item.filename?.includes(".") ? item.filename.split(".").pop()!.toLowerCase() : "";
  if (KIND_BY_MEDIA[media]) return KIND_BY_MEDIA[media];
  if (KIND_BY_EXTENSION[extension]) return KIND_BY_EXTENSION[extension];
  const [group, subtype = ""] = media.split("/");
  if (group === "image") {
    const name = (subtype === "jpeg" ? "jpg" : subtype.replace(/^svg\+xml$/, "svg").replace(/^x-/, "")).toUpperCase();
    return name && name.length <= 4 ? `${name} image` : "Image";
  }
  if (group === "audio") return "Audio";
  if (group === "video") return "Video";
  if (group === "text") return "Text file";
  return "File";
}

export const TYPE_LABEL: Record<SpaceItem["type"], string> = {
  folder: "Folder",
  page: "Page",
  slides: "Slides",
  image: "Image",
  file: "File",
};
