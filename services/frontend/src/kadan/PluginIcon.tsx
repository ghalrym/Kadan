import type { CSSProperties } from "react";
import { Code2, Image, Plug, Sparkles } from "lucide-react";
import type { McpServer } from "./integrations";

export default function PluginIcon({
  preset,
  name,
  slug,
  size = 40,
}: {
  preset: McpServer["preset"] | "builtin";
  name: string;
  slug?: string;
  size?: number;
}) {
  // Without a name (the "connect your own app" entry) the tile shows a plug in a calm teal.
  const hue = name.trim() ? [...name].reduce((sum, char) => sum + char.charCodeAt(0), 0) % 360 : 175;
  let content;
  if (preset === "t3_code") {
    content = <Code2 size={size * 0.5} />;
  } else if (preset === "builtin") {
    content = slug === "images" ? <Image size={size * 0.5} /> : <Sparkles size={size * 0.5} />;
  } else {
    content = name.trim()[0]?.toUpperCase() || <Plug size={size * 0.5} />;
  }
  return (
    <span
      className={`plugin-icon ${preset}`}
      aria-hidden="true"
      style={{ width: size, height: size, "--plugin-h": hue } as CSSProperties}
    >
      {content}
    </span>
  );
}
