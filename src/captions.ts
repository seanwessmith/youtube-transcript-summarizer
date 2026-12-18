export interface CaptionTrack {
  language: string;
  automatic: boolean;
}

export function selectCaptionTracks(
  metadata: { subtitles?: Record<string, unknown>; automatic_captions?: Record<string, unknown> },
  language: string,
): CaptionTrack[] {
  const matches = (key: string) => key === language ||
    (!language.includes("-") && key.startsWith(`${language}-`));
  const tracks: CaptionTrack[] = [];
  for (const [available, automatic] of [
    [metadata.subtitles, false], [metadata.automatic_captions, true],
  ] as const) {
    const keys = Object.keys(available ?? {}).filter(matches).filter((key) =>
      Array.isArray(available?.[key]) && (available[key] as unknown[]).length > 0);
    keys.sort((a, b) => Number(b === language) - Number(a === language) || a.localeCompare(b));
    tracks.push(...keys.map((key) => ({ language: key, automatic })));
  }
  return tracks;
}

export async function tryCaptionTracks(
  tracks: CaptionTrack[],
  download: (track: CaptionTrack) => Promise<string | null>,
  recoverable: (error: unknown) => boolean,
): Promise<string | null> {
  for (const track of tracks) {
    try {
      const transcript = await download(track);
      if (transcript) return transcript;
    } catch (error) {
      if (!recoverable(error)) throw error;
    }
  }
  return null;
}
