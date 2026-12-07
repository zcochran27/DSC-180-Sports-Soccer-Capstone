import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" so the built app works from any folder or static host (GitHub Pages, Netlify, a shared drive).
export default defineConfig({ plugins: [react()], base: "./" });
