/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        void: "#040507",
        surface: "#0B0D11",
        elevated: "#10131A",
        hairline: "#1A1E26",
        sar: "#F59E0B",
        opt: "#10B981",
        signal: "#FF6B00",
      },
      fontFamily: {
        sans: ['"Space Grotesk"', "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};
