"use client";

import Link from "next/link";
import { getRecent, getStatus } from "@/lib/api";
import { useAccount, useRiotId } from "@/lib/account";
import { authEnabled } from "@/lib/auth";
import { DemoCarousel } from "@/lib/demo";
import { RecentDuos } from "@/lib/recent";
import { useRemote } from "@/lib/remote";
import { Verdict } from "@/lib/verdict";

const BANDS = [
  { score: 60, range: "55 and up" },
  { score: 52, range: "50 to 54" },
  { score: 48, range: "46 to 49" },
  { score: 40, range: "45 and below" },
];

export default function Home() {
  const account = useAccount();
  const yours = useRiotId();
  const canAsk = !authEnabled || account.signedIn;
  const { data: status, error } = useRemote(canAsk ? getStatus : null, `status|${canAsk}`);
  const { data: recent } = useRemote(getRecent, "recent");

  return (
    <main>
      <h1>Find out which friends you play best with in ranked.</h1>
      <p className="sub">Enter two Riot IDs and get a duo score from how each of you plays.</p>
      <form method="get" action="/duo/" className="pair quick">
        <label>Your Riot ID <input key={yours} name="a" defaultValue={yours} placeholder="name#tag" autoCapitalize="none" autoCorrect="off" spellCheck={false} required /></label>
        <label>Friend&apos;s Riot ID <input name="b" placeholder="name#tag" autoCapitalize="none" autoCorrect="off" spellCheck={false} required /></label>
        <button type="submit">Check this duo</button>
      </form>
      {authEnabled && <p className="or">You don&apos;t need an account. Sign in to save your checks.</p>}

      <h3>How to use it</h3>
      <div className="ways">
        <p><Link href="/friends/">Rank your friends</Link>Enter your Riot ID and your friends&apos; Riot IDs. Each friend gets a score.</p>
        <p><Link href="/duo/">Check one duo</Link>Enter your Riot ID and one friend&apos;s Riot ID to get a score for the two of you.</p>
      </div>

      <h3>What the score means</h3>
      <p>50 is an average duo for your two positions. Higher is better.</p>
      <ul className="legend">
        {BANDS.map((band) => (
          <li key={band.range}><Verdict score={band.score} /> <span className="range">{band.range}</span></li>
        ))}
      </ul>

      {recent && recent.duos.length > 0 && (
        <>
          <h3>Recent predictions</h3>
          <RecentDuos duos={recent.duos} />
        </>
      )}

      <h3>Top Challenger duos</h3>
      <DemoCarousel />

      <h3>How it works</h3>
      <div className="steps">
      <p>
        Your playstyle is how you tend to react to events and what events you initiate. When you play with a teammate who likes to take dragon, what are you doing?
        Where are you when you ward in the first 5 minutes? Where do you stand in lane against your opponent? We count what you did each time.
      </p>
      <p>
        We don&apos;t need all your games or even the ones together. Our evaluation starts from what the average player in your position does, learned from over 100,000
        Master+ games. Each of your games further define your playstyle. League is a repetitive game so there's lots to learn about you.
      </p>
      <p>
        From both playstyles, your champions, and any games you two played together, your score predicts how far ahead your two
        positions will be in gold at 20 minutes. Teams that are ahead at 20 minutes win more often.
      </p>
      </div>
      <p className="sub">A score is simply a prediction. Any one game can go either way but higher scores often result in a higher winrate.</p>

      {error && <div className="gate"><strong>The server isn&apos;t reachable right now.</strong>{error}</div>}
      {status?.run && <p className="footer">Model {status.run.id}</p>}
    </main>
  );
}
