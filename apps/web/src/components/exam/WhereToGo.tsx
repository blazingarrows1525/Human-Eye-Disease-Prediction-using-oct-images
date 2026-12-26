import { Part } from "./Report";

const PLACES = [
  {
    where: "India",
    text: "Under the national blindness program, government district hospitals and many eye charities examine eyes and remove cataracts for free. It also gives free glasses to schoolchildren and to older people who need them for reading.",
    name: "National Programme for Control of Blindness",
    href: "https://npcbvi.mohfw.gov.in/",
  },
  {
    where: "United Kingdom",
    text: "The NHS pays for your sight test if you’re under 16, 60 or over, have diabetes or glaucoma, are 40 or over with a parent, brother, sister or child who has glaucoma, or get certain benefits. In Scotland it’s free for everybody who lives there.",
    name: "NHS free sight tests",
    href: "https://www.nhs.uk/nhs-services/opticians/free-nhs-eye-tests-and-optical-vouchers/",
  },
  {
    where: "United States",
    text: "Volunteer eye doctors of EyeCare America examine people of 65 and over who haven’t seen one in three years, often at no cost, and younger people with a high risk of glaucoma.",
    name: "EyeCare America",
    href: "https://www.aao.org/eyecare-america",
  },
];

/** A test at home should never be the end of the road just because an exam costs money. */
export function WhereToGo() {
  return (
    <Part title="Get an exam for little or nothing" text="Drops, a lamp and a look inside your eye find what no screen can. Money needn’t be in the way: university eye clinics and charity hospitals are often cheap or free too.">
      <dl className="grid gap-x-10 gap-y-8 sm:grid-cols-3">
        {PLACES.map(({ where, text, name, href }) => (
          <div key={where}>
            <dt className="text-2xl font-bold tracking-tight">{where}</dt>
            <dd className="mt-2">
              {text}{" "}
              <a href={href} className="link">
                {name}
              </a>
            </dd>
          </div>
        ))}
      </dl>
    </Part>
  );
}
