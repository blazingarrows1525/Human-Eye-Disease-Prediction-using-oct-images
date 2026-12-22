import type { Metadata, Viewport } from "next";
import { Atkinson_Hyperlegible_Next } from "next/font/google";
import localFont from "next/font/local";
import { SiteFooter } from "@/components/layout/SiteFooter";
import { SiteHeader } from "@/components/layout/SiteHeader";
import { ScanProvider } from "@/components/scan/ScanProvider";
import "./globals.css";

// Drawn by the Braille Institute for readers with low vision.
const atkinson = Atkinson_Hyperlegible_Next({ subsets: ["latin"], variable: "--font-atkinson", adjustFontFallback: false });
const optician = localFont({ src: "../fonts/Optician-Sans.woff2", variable: "--font-optician" });

export const metadata: Metadata = {
  title: "RetinaScope AI: retinal OCT scans, read closely",
  description:
    "Follow light through a real eye, then upload an OCT scan. An open research model looks for wet AMD, diabetic macular edema and drusen, and says when it isn’t sure.",
  // No title or description here, so each page is shared under its own.
  openGraph: { type: "website" },
};
export const viewport: Viewport = { themeColor: "#000000" };

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${atkinson.variable} ${optician.variable}`}>
      <body>
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:fixed focus:top-4 focus:left-4 focus:z-50 focus:rounded-md focus:bg-white focus:px-4 focus:py-2 focus:font-bold focus:text-limbus"
        >
          Skip to main content
        </a>
        <SiteHeader />
        <main id="main-content">
          <ScanProvider>{children}</ScanProvider>
        </main>
        <SiteFooter />
      </body>
    </html>
  );
}
