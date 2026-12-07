import { useMemo } from "react";
import QRCode from "qrcode";

interface Props {
  value: string;
  size?: number;
  label?: string;
}

/** Crisp inline SVG QR code rendered on a high-contrast white quiet zone for reliable phone scanning. */
export default function QrCodeSvg({ value, size = 200, label = "QR code to connect your phone" }: Props) {
  const matrix = useMemo(() => {
    const qr = QRCode.create(value, { errorCorrectionLevel: "M" });
    return { size: qr.modules.size, data: qr.modules.data };
  }, [value]);

  const quiet = 3;
  const total = matrix.size + quiet * 2;
  const cells: string[] = [];
  for (let y = 0; y < matrix.size; y += 1) {
    for (let x = 0; x < matrix.size; x += 1) {
      if (matrix.data[y * matrix.size + x]) {
        cells.push(`M${x + quiet},${y + quiet}h1v1h-1z`);
      }
    }
  }

  return (
    <svg
      className="kadan-qr-svg"
      width={size}
      height={size}
      viewBox={`0 0 ${total} ${total}`}
      role="img"
      aria-label={label}
      shapeRendering="crispEdges"
    >
      <rect width={total} height={total} fill="#ffffff" rx="1.5" />
      <path d={cells.join("")} fill="#111111" />
    </svg>
  );
}
