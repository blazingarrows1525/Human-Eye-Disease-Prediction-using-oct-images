import { EyeTest } from "@/components/home/EyeTest";
import { Misses } from "@/components/home/Misses";
import { ReadYours } from "@/components/home/ReadYours";
import { SpotIt } from "@/components/home/SpotIt";
import { Journey } from "@/components/journey/Journey";
import { Opening } from "@/components/opening/Opening";
import { Sight } from "@/components/sight/Sight";

export default function HomePage() {
  return (
    <>
      <Opening />
      <Journey />
      <SpotIt />
      <Sight />
      <EyeTest />
      <Misses />
      <ReadYours />
    </>
  );
}
