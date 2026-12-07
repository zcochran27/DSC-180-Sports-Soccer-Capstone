import { useState } from "react";
import { initials } from "../lib/format";

// The Wyscout photo when there is one, else the player's initials (photo URLs that fail also fall back).
export default function Avatar({ name, photo, size = 38, square = false }: { name: string; photo: string | null; size?: number; square?: boolean }) {
  const [failed, setFailed] = useState(false);
  const style = { width: size, height: size, borderRadius: square ? 12 : "50%", fontSize: Math.round(size * 0.34) };
  if (photo && !failed) {
    return <img className="avatar" src={photo} alt="" style={{ ...style, objectFit: "cover" }} onError={() => setFailed(true)} />;
  }
  return <div className="avatar" aria-hidden="true" style={style}>{initials(name)}</div>;
}
