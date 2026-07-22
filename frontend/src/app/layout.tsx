import type { Metadata } from "next";

import { Sidebar } from "@/components/layout/sidebar";
import { Providers } from "./providers";
import "./globals.css";

export const metadata: Metadata = {
  title: "rag-local",
  description: "Fully local Retrieval-Augmented Generation",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>
        <Providers>
          <div className="flex h-screen overflow-hidden">
            <Sidebar />
            <main className="flex-1 overflow-y-auto">
              <div className="mx-auto max-w-6xl p-6 md:p-8">{children}</div>
            </main>
          </div>
        </Providers>
      </body>
    </html>
  );
}
