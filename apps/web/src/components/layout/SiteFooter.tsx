import Link from "next/link";
import { GLOBAL_DISCLAIMER, PAGES } from "@/lib/content";

const CREDITS = [
  { what: "Iris", who: "Osmo Lundell", license: "CC BY-SA 4.0, cropped, relit and set in a 3D model", href: "https://commons.wikimedia.org/wiki/File:Iris_of_human_male.jpg" },
  { what: "Retina", who: "Mikael Häggström", license: "CC0", href: "https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg" },
  { what: "Shop front", who: "Andy Li", license: "CC0", href: "https://commons.wikimedia.org/wiki/File:Mariage_Fr%C3%A8res,_Covent_Garden,_London_2025-05-12.jpg" },
  { what: "Central serous scan", who: "Yoanmb", license: "CC BY-SA 4.0, cropped", href: "https://commons.wikimedia.org/wiki/File:Central_serous_chorioretinopathy.jpg" },
  { what: "OCT scans", who: "Kermany et al.", license: "CC BY 4.0, some blurred or tinted", href: "https://data.mendeley.com/datasets/rscbjbr9sj/3" },
  { what: "OCT scans", who: "Kulyabin et al., OCTDL", license: "CC BY 4.0", href: "https://data.mendeley.com/datasets/sncdhf53xc/4" },
  { what: "Eye-chart letters", who: "Optician Sans", license: "SIL OFL", href: "https://github.com/anewtypeofinterference/Optician-Sans" },
];

export function SiteFooter() {
  return (
    <footer className="bg-limbus text-white print:bg-white print:text-black">
      <div className="grid gap-12 px-6 py-16 sm:px-10 lg:grid-cols-[1.3fr_0.7fr_1.2fr] lg:px-14 print:py-6">
        <div>
          <p className="text-2xl font-bold tracking-tight">Not a medical device</p>
          <p className="mt-3 max-w-[56ch] text-white/85 print:text-black">{GLOBAL_DISCLAIMER}</p>
        </div>
        <nav aria-label="Footer" className="print:hidden">
          <ul className="grid gap-2">
            {PAGES.map((page) => (
              <li key={page.href}>
                <Link href={page.href} className="hover:underline">
                  {page.label}
                </Link>
              </li>
            ))}
          </ul>
        </nav>
        <div className="print:hidden">
          <p className="font-bold">Real pictures, with thanks</p>
          <ul className="mt-3 grid gap-1.5 text-base text-white/85">
            {CREDITS.map((credit) => (
              <li key={credit.href}>
                {credit.what}: <a href={credit.href} className="link">{credit.who}</a> ({credit.license})
              </li>
            ))}
          </ul>
        </div>
      </div>
    </footer>
  );
}
