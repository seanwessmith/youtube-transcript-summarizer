import { expect, test } from "bun:test";
import { selectCaptionTracks, tryCaptionTracks } from "./captions.ts";

test("provided regional captions precede automatic exact-language captions", () => {
  expect(selectCaptionTracks({ subtitles: { "en-US": [{}] }, automatic_captions: { en: [{}], fr: [{}] } }, "en")).toEqual([
    { language: "en-US", automatic: false }, { language: "en", automatic: true },
  ]);
});

test("explicit regions stay exact and empty tracks are excluded", () => {
  expect(selectCaptionTracks({ subtitles: { en: [{}], "en-US": [{}], "en-GB": [] } }, "en-US")).toEqual([
    { language: "en-US", automatic: false },
  ]);
  expect(selectCaptionTracks({}, "en")).toEqual([]);
});

test("a rate-limited caption does not prevent trying the next track", async () => {
  const tracks = selectCaptionTracks({ subtitles: { en: [{}], "en-US": [{}] } }, "en");
  const attempted: string[] = [];
  expect(await tryCaptionTracks(tracks, async (track) => {
    attempted.push(track.language);
    if (track.language === "en") throw new Error("429");
    return "captions";
  }, (error) => error instanceof Error && error.message === "429")).toBe("captions");
  expect(attempted).toEqual(["en", "en-US"]);
});

test("successful captions stop retries; fatal failures propagate", async () => {
  const tracks = selectCaptionTracks({ subtitles: { "en-US": [{}] }, automatic_captions: { en: [{}] } }, "en");
  let calls = 0;
  expect(await tryCaptionTracks(tracks, async () => { calls++; return "text"; }, () => false)).toBe("text");
  expect(calls).toBe(1);
  await expect(tryCaptionTracks(tracks, async () => { throw new Error("sign-in required"); }, () => false)).rejects.toThrow("sign-in required");
  expect(await tryCaptionTracks(tracks, async () => null, () => false)).toBeNull();
});
