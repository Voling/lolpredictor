"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { authEnabled, onSignInChange, signedIn } from "./auth";

export function SiteHeader() {
  const pathname = usePathname();
  const [member, setMember] = useState(false);
  useEffect(() => {
    const read = () => setMember(signedIn());
    read();
    return onSignInChange(read);
  }, [pathname]);
  const links = [
    { href: "/friends/", label: "Rank friends" },
    { href: "/duo/", label: "Check a duo" },
    ...(authEnabled && member ? [{ href: "/history/", label: "Past checks" }] : []),
    ...(authEnabled ? [{ href: "/account/", label: "Account" }] : []),
  ];
  return (
    <header className="site-header">
      <div className="site-header-inner">
        <Link href="/" className="wordmark"><span>lol</span>predictor</Link>
        <nav className="site-nav" aria-label="Main">
          {links.map((link) => (
            <Link key={link.href} href={link.href} aria-current={pathname.startsWith(link.href.slice(0, -1)) ? "page" : undefined}>{link.label}</Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
