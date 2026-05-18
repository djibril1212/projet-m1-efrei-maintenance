import Link from "next/link";
import { Factory, Github } from "lucide-react";

export function Footer() {
  return (
    <footer className="border-t bg-muted/30">
      <div className="container mx-auto flex max-w-6xl flex-col items-center justify-between gap-3 px-4 py-6 text-sm text-muted-foreground sm:flex-row">
        <div className="flex items-center gap-2">
          <Factory className="h-4 w-4" />
          <span>PredictiveMaint — M1 EFREI 2025-26</span>
        </div>
        <div className="flex items-center gap-4">
          <Link href="/contact" className="hover:text-foreground transition-colors">
            Contact
          </Link>
          <a
            href="http://localhost:8000/docs"
            target="_blank"
            rel="noreferrer"
            className="hover:text-foreground transition-colors"
          >
            API Docs
          </a>
          <a
            href="https://github.com"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1 hover:text-foreground transition-colors"
          >
            <Github className="h-3.5 w-3.5" /> Source
          </a>
        </div>
      </div>
    </footer>
  );
}
