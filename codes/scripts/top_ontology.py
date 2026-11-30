# used libraries
import hashlib
import re
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin

import config


# namespaces read from the owl files
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"
SKOS = "http://www.w3.org/2004/02/skos/core#"
XML = "http://www.w3.org/XML/1998/namespace"
DC_TERMS = "http://purl.org/dc/terms/"
DC_ELEMENTS = "http://purl.org/dc/elements/1.1/"
IAO_DEFINITION = "http://purl.obolibrary.org/obo/IAO_0000115"

# kinds of file read from ontology/
SUFFIXES = (".owl", ".rdf", ".xml")

# types of the entities that are read
CLASS_TYPES = (f"{OWL}Class", f"{RDFS}Class")
PROPERTY_TYPES = (f"{OWL}ObjectProperty",)

# tags of the labels in rdf/xml
LABEL_TAGS = (f"{{{RDFS}}}label", f"{{{SKOS}}}prefLabel")

# whichever of these an ontology uses for its definitions,
# in the order they are trusted
DEFINITION_TAGS = (f"{{{SKOS}}}definition", "{http://purl.obolibrary.org/obo/}IAO_0000115",
                   f"{{{RDFS}}}comment", f"{{{DC_TERMS}}}description",
                   f"{{{DC_ELEMENTS}}}description")
TITLE_TAGS = (f"{{{DC_TERMS}}}title", f"{{{DC_ELEMENTS}}}title", f"{{{RDFS}}}label")

# anything that is not a letter or a number is ignored in the keys
KEY_NOISE = re.compile(r"[^a-z0-9]+")

# the definitions shown in the prompt are cut at this size
MAX_DEFINITION_CHARS = 260


# class or object property of an ontology
@dataclass
class Entity:

    # entity attributes
    iri: str
    label: str
    definition: str = ""
    parents: list = field(default_factory=list)
    domain: list = field(default_factory=list)
    range: list = field(default_factory=list)
    inverse: str = ""

    # returns the iri and the label
    def build_dict(self):
        return {"iri": self.iri, "label": self.label}


# ontology read from one file or from every file of ontology/
@dataclass
class Ontology:

    # ontology attributes
    path: Path
    name: str
    iri: str
    signature: str
    classes: dict
    properties: dict

    # the files the ontology was read from, one, or
    # every file of ontology/ once they are combined
    parts: list = field(default_factory=list)

    # iris of the files that have one
    @property
    def iris(self):
        found = []
        for part in self.parts or [self]:
            if part.iri:
                found.append(part.iri)
        return found

    # names of the files
    @property
    def file_names(self):
        names = []
        for part in self.parts or [self]:
            names.append(part.path.name)
        return names

    # finds the class the model wrote
    def find_class(self, written):
        return find_entity(self.classes, written)

    # finds the property the model wrote
    def find_property(self, written):
        return find_entity(self.properties, written)

    # returns the class and every class above it, following
    # only the named superclasses
    def find_ancestors(self, iri):
        seen = set()
        waiting = [iri]
        while waiting:
            current = waiting.pop()
            if current in seen:
                continue
            seen.add(current)
            entity = self.classes.get(current)
            if entity is not None:
                waiting.extend(entity.parents)
        return seen

    # checks if the class is one of the allowed ones or is under
    # one of them, without any restriction everything fits
    def fits(self, class_iri, allowed):
        if not allowed:
            return True
        return bool(self.find_ancestors(class_iri) & set(allowed))

    # returns the first named property this one specialises, or None
    def find_parent_property(self, iri):
        entity = self.properties.get(iri)
        if entity is None:
            return None

        for parent in entity.parents:
            if parent in self.properties:
                return self.properties[parent]
        return None

    # describes the classes by their labels, joined by "or"
    def describe(self, iris):
        labels = []
        for iri in iris:
            if iri in self.classes:
                labels.append(self.classes[iri].label)
            else:
                labels.append(iri)
        return " or ".join(labels)


# key that ignores the case, the spaces and the punctuation
def build_key(text):
    return " ".join(KEY_NOISE.sub(" ", str(text or "").lower()).split())


# returns the last segment of the iri
def read_local_name(iri):
    return re.split(r"[#/]", iri.rstrip("#/"))[-1]


# keeps the first time each value appears, in its order
def unique_in_order(values):
    return list(dict.fromkeys(values))


# finds the entity the model meant by its label, its iri or the
# last segment of the iri, ignoring case, spaces and punctuation
def find_entity(entities, written):
    key = build_key(written)
    if not key or key in ("none", "null", "n a"):
        return None

    for entity in entities.values():
        names = (build_key(entity.label), build_key(entity.iri),
                 build_key(read_local_name(entity.iri)))
        if key in names:
            return entity
    return None


# returns every ontology of ontology/ by name, the setting
# TOP_ONTOLOGY_FILE adds a file kept somewhere else
def find_files():
    found = []
    if config.ONTOLOGY_DIR.is_dir():
        for path in config.ONTOLOGY_DIR.iterdir():
            if path.is_file() and path.suffix.lower() in SUFFIXES:
                found.append(path)
        found.sort()

    # adds the file of the setting when it is not in the folder
    chosen = config.read_text_setting("TOP_ONTOLOGY_FILE", "")
    if chosen:
        path = Path(chosen).expanduser()
        if not path.is_absolute():
            path = config.BASE_DIR / path

        resolved = set()
        for item in found:
            resolved.add(item.resolve())
        if path.resolve() not in resolved:
            found.append(path)
    return found


# returns the english value of the first tag that has one,
# otherwise the value without language, otherwise the first
def choose_text(element, tags):
    for tag in tags:
        values = []
        for child in element.findall(tag):
            language = child.get(f"{{{XML}}}lang") or ""
            text = " ".join((child.text or "").split())
            if text:
                values.append((language, text))

        for language, text in values:
            if language.lower().startswith("en"):
                return text
        for language, text in values:
            if not language:
                return text
        if values:
            return values[0][1]
    return ""


# returns the full iri the element points to, or None
def read_reference(element, base):
    value = element.get(f"{{{RDF}}}about") or element.get(f"{{{RDF}}}resource")
    if value is None and element.get(f"{{{RDF}}}ID"):
        value = "#" + element.get(f"{{{RDF}}}ID")

    if value:
        return urljoin(base, value)
    return None


# reads a domain or a range: one named class or the classes of a union
def read_targets(element, base):
    reference = read_reference(element, base)
    if reference:
        return [reference]

    found = []
    for union in element.iter(f"{{{OWL}}}unionOf"):
        for member in union:
            reference = read_reference(member, base)
            if reference:
                found.append(reference)
    return found


# returns the tag of the element and its rdf types
def read_types(element, base):
    types = [element.tag.replace("{", "").replace("}", "")]
    for child in element.findall(f"{{{RDF}}}type"):
        types.append(read_reference(child, base))
    return types


# checks if the entity is marked as deprecated
def is_deprecated(element):
    for child in element.findall(f"{{{OWL}}}deprecated"):
        if (child.text or "").strip().lower() == "true":
            return True
    return False


# cuts the definition at the last word that fits
def shorten(text):
    if len(text) <= MAX_DEFINITION_CHARS:
        return text
    return text[:MAX_DEFINITION_CHARS].rsplit(" ", 1)[0] + "…"


# reads one entity of rdf/xml
def read_entity(element, base, iri):
    entity = Entity(iri=iri, label=choose_text(element, LABEL_TAGS) or read_local_name(iri),
                    definition=choose_text(element, DEFINITION_TAGS))

    # loop over the axioms inside the entity
    for child in element:
        if child.tag in (f"{{{RDFS}}}subClassOf", f"{{{RDFS}}}subPropertyOf"):
            reference = read_reference(child, base)
            if reference:
                entity.parents.append(reference)
        elif child.tag == f"{{{RDFS}}}domain":
            entity.domain += read_targets(child, base)
        elif child.tag == f"{{{RDFS}}}range":
            entity.range += read_targets(child, base)
        elif child.tag == f"{{{OWL}}}inverseOf":
            entity.inverse = read_reference(child, base) or ""
    return entity


# reads the classes and object properties an owl file declares, in
# rdf/xml or owl/xml, with labels, definitions, superclasses, domains,
# ranges and inverses, I do not follow the imported ontologies, only
# what the file itself declares is offered
def load(path):
    data = path.read_bytes()
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as error:
        raise ValueError(f"{path.name} is not an OWL file in RDF/XML or OWL/XML ({error}); "
                         "save it in one of those syntaxes, for instance with Protégé.") from None

    # each syntax has its own reader
    if root.tag == f"{{{OWL}}}Ontology":
        name, iri, classes, properties = read_owl_xml(root, path)
    else:
        name, iri, classes, properties = read_rdf_xml(root, path)

    # an inverse is often declared on one side only
    for entity in properties.values():
        other = properties.get(entity.inverse)
        if other is not None and not other.inverse:
            other.inverse = entity.iri

    if not classes and not properties:
        raise ValueError(f"{path.name} declares no class and no object property.")

    return Ontology(path=path, name=name, iri=iri,
                    signature=hashlib.sha1(data).hexdigest(),
                    classes=classes, properties=properties)


# checks if one of the types is in the wanted ones
def has_any_type(types, wanted):
    for kind in types:
        if kind in wanted:
            return True
    return False


# reads an ontology in rdf/xml, one element per entity
def read_rdf_xml(root, path):
    base = root.get(f"{{{XML}}}base") or path.resolve().as_uri()
    name = path.stem
    iri = ""
    classes = {}
    properties = {}

    for element in root:
        # the header of the ontology has its iri and title
        if element.tag == f"{{{OWL}}}Ontology":
            iri = read_reference(element, base) or ""
            name = choose_text(element, TITLE_TAGS) or name
            continue

        identifier = read_reference(element, base)
        if not identifier or is_deprecated(element):
            continue

        types = read_types(element, base)
        if has_any_type(types, CLASS_TYPES):
            classes[identifier] = read_entity(element, base, identifier)
        elif has_any_type(types, PROPERTY_TYPES):
            properties[identifier] = read_entity(element, base, identifier)

    return name, iri, classes, properties


# annotation properties of owl/xml, in the order they are trusted
OWL_XML_LABELS = (f"{RDFS}label", f"{SKOS}prefLabel")
OWL_XML_DEFINITIONS = (f"{SKOS}definition", IAO_DEFINITION, f"{RDFS}comment",
                       f"{DC_TERMS}description", f"{DC_ELEMENTS}description")
OWL_XML_TITLES = (f"{DC_TERMS}title", f"{DC_ELEMENTS}title", f"{RDFS}label")


# returns the iri an owl/xml element names, full or abbreviated
def read_owl_xml_iri(element, base, prefixes):
    if element is None:
        return None

    # full iri
    if element.get("IRI") is not None:
        return urljoin(base, element.get("IRI"))
    if element.tag == f"{{{OWL}}}IRI" and element.text:
        return urljoin(base, element.text.strip())

    # abbreviated iri, as prefix:name
    abbreviated = element.get("abbreviatedIRI")
    if element.tag == f"{{{OWL}}}AbbreviatedIRI":
        abbreviated = (element.text or "").strip()
    if abbreviated and ":" in abbreviated:
        prefix, local = abbreviated.split(":", 1)
        if prefix in prefixes:
            return prefixes[prefix] + local
    return None


# returns the english value of the first annotation property
# that has one, in the same way as choose_text
def choose_annotation(values, properties):
    for prop in properties:
        found = []
        for kind, language, text in values:
            if kind == prop and text:
                found.append((language, text))

        for language, text in found:
            if language.lower().startswith("en"):
                return text
        for language, text in found:
            if not language:
                return text
        if found:
            return found[0][1]
    return ""


# returns the named entities of an axiom argument,
# one entity or the members of a union
def read_named(element, tag, base, prefixes):
    namespace = f"{{{OWL}}}"
    if element is None:
        return []

    # one named entity
    if element.tag == namespace + tag:
        found = read_owl_xml_iri(element, base, prefixes)
        if found:
            return [found]
        return []

    # the members of a union
    if element.tag == namespace + "ObjectUnionOf":
        members = []
        for member in element:
            if member.tag != namespace + tag:
                continue
            found = read_owl_xml_iri(member, base, prefixes)
            if found:
                members.append(found)
        return members
    return []


# builds an entity of owl/xml from what the axioms said about it
def build_owl_xml_entity(identifier, annotations, parents, domains, ranges):
    values = annotations.get(identifier, [])
    return Entity(iri=identifier,
                  label=choose_annotation(values, OWL_XML_LABELS) or read_local_name(identifier),
                  definition=choose_annotation(values, OWL_XML_DEFINITIONS),
                  parents=unique_in_order(parents.get(identifier, [])),
                  domain=unique_in_order(domains.get(identifier, [])),
                  range=unique_in_order(ranges.get(identifier, [])))


# reads the owl/xml syntax that protégé also writes, where the
# declarations and the axioms are each an element of their own,
# instead of one element per entity
def read_owl_xml(root, path):
    namespace = f"{{{OWL}}}"
    base = root.get(f"{{{XML}}}base") or path.resolve().as_uri()
    iri = root.get("ontologyIRI") or ""

    # the known prefixes plus the ones of the file
    prefixes = {"owl": OWL, "rdf": RDF, "rdfs": RDFS, "xsd": "http://www.w3.org/2001/XMLSchema#",
                "skos": SKOS, "dc": DC_ELEMENTS, "dcterms": DC_TERMS}
    for element in root.findall(f"{namespace}Prefix"):
        prefixes[element.get("name") or ""] = element.get("IRI") or ""

    declared = {"Class": set(), "ObjectProperty": set()}
    annotations = {}
    deprecated = set()
    title = []
    parents = {}
    domains = {}
    ranges = {}
    inverses = []

    # loop over the axioms of the file
    for element in root:
        if element.tag.startswith(namespace):
            tag = element.tag[len(namespace):]
        else:
            tag = element.tag
        children = list(element)

        # declaration of a class or a property
        if tag == "Declaration" and children:
            kind = children[0].tag[len(namespace):]
            declared_iri = read_owl_xml_iri(children[0], base, prefixes)
            if kind in declared and declared_iri:
                declared[kind].add(declared_iri)

        # label, definition or deprecation of an entity
        elif tag == "AnnotationAssertion" and len(children) >= 3:
            prop = read_owl_xml_iri(children[0], base, prefixes)
            subject = read_owl_xml_iri(children[1], base, prefixes)
            value = children[2]
            if not prop or not subject:
                continue
            text = " ".join((value.text or "").split())
            if prop == f"{OWL}deprecated" and text.lower() == "true":
                deprecated.add(subject)
            annotations.setdefault(subject, []).append(
                (prop, value.get(f"{{{XML}}}lang") or "", text))

        # annotation of the ontology itself, like its title
        elif tag == "Annotation" and len(children) >= 2:
            prop = read_owl_xml_iri(children[0], base, prefixes)
            title.append((prop, children[1].get(f"{{{XML}}}lang") or "",
                          " ".join((children[1].text or "").split())))

        # superclass or superproperty
        elif tag in ("SubClassOf", "SubObjectPropertyOf") and len(children) >= 2:
            if tag == "SubClassOf":
                kind = "Class"
            else:
                kind = "ObjectProperty"
            child = read_named(children[-2], kind, base, prefixes)
            parent = read_named(children[-1], kind, base, prefixes)
            if child and parent:
                parents.setdefault(child[0], []).extend(parent)

        # domain or range of a property
        elif tag in ("ObjectPropertyDomain", "ObjectPropertyRange") and len(children) >= 2:
            prop = read_named(children[0], "ObjectProperty", base, prefixes)
            if tag == "ObjectPropertyDomain":
                target = domains
            else:
                target = ranges
            if prop:
                target.setdefault(prop[0], []).extend(
                    read_named(children[1], "Class", base, prefixes))

        # pair of inverse properties
        elif tag == "InverseObjectProperties" and len(children) >= 2:
            first = read_named(children[0], "ObjectProperty", base, prefixes)
            second = read_named(children[1], "ObjectProperty", base, prefixes)
            if first and second:
                inverses.append((first[0], second[0]))

    # builds the classes and the properties that are not deprecated
    classes = {}
    for identifier in sorted(declared["Class"]):
        if identifier not in deprecated and not identifier.startswith(OWL):
            classes[identifier] = build_owl_xml_entity(identifier, annotations,
                                                       parents, domains, ranges)

    properties = {}
    for identifier in sorted(declared["ObjectProperty"]):
        if identifier not in deprecated and not identifier.startswith(OWL):
            properties[identifier] = build_owl_xml_entity(identifier, annotations,
                                                          parents, domains, ranges)

    for first, second in inverses:
        if first in properties and not properties[first].inverse:
            properties[first].inverse = second

    name = choose_annotation(title, OWL_XML_TITLES) or path.stem
    return name, iri, classes, properties


# joins the same iri declared by two files, the label and the
# definition of the first file win, and what only the second
# one says is added
def merge_entity(kept, other):
    if kept.label == read_local_name(kept.iri) and other.label != read_local_name(other.iri):
        kept.label = other.label
    kept.definition = kept.definition or other.definition
    kept.inverse = kept.inverse or other.inverse

    for key in ("parents", "domain", "range"):
        merged = list(getattr(kept, key))
        for iri in getattr(other, key):
            if iri not in getattr(kept, key):
                merged.append(iri)
        setattr(kept, key, merged)


# checks if the label marks the entity as obsolete
def is_obsolete(entity):
    return build_key(entity.label).startswith("obsolete")


# copies an entity, with its own lists
def copy_entity(entity):
    return Entity(iri=entity.iri, label=entity.label,
                  definition=entity.definition,
                  parents=list(entity.parents),
                  domain=list(entity.domain), range=list(entity.range),
                  inverse=entity.inverse)


# replaces each iri by the one it was joined to, without repeating
def resolve_aliases(iris, aliases):
    resolved = []
    for iri in iris:
        resolved.append(aliases.get(iri, iri))
    return unique_in_order(resolved)


# builds one ontology from all of them, joining the classes and
# relations by iri and by label across files, so a file that
# repeats another (bfo inside a domain ontology, a copy with
# another name or other iris) adds nothing twice, a file that
# adds nothing is left out of the name
def combine(ontologies):
    classes = {}
    properties = {}
    aliases = {}
    adding = []

    # loop over the files
    for ontology in ontologies:
        added = False
        for target, entities in ((classes, ontology.classes), (properties, ontology.properties)):
            # the entities already kept, by label
            by_label = {}
            for iri, entity in target.items():
                by_label[build_key(entity.label)] = iri

            for iri, entity in entities.items():
                if is_obsolete(entity):
                    continue

                # the same iri or the same label joins the kept entity
                if iri in target:
                    kept = iri
                else:
                    kept = by_label.get(build_key(entity.label))
                if kept is not None:
                    if iri != kept:
                        aliases.setdefault(iri, kept)
                    merge_entity(target[kept], entity)
                    continue

                # a new entity
                target[iri] = copy_entity(entity)
                by_label[build_key(entity.label)] = iri
                added = True
        if added:
            adding.append(ontology)

    # points the references to the kept entities
    for entity in list(classes.values()) + list(properties.values()):
        parents = []
        for iri in resolve_aliases(entity.parents, aliases):
            if iri != entity.iri:
                parents.append(iri)
        entity.parents = parents
        entity.domain = resolve_aliases(entity.domain, aliases)
        entity.range = resolve_aliases(entity.range, aliases)
        entity.inverse = aliases.get(entity.inverse, entity.inverse)

    # the alignment needs classes and relations
    if not classes or not properties:
        raise ValueError(f"the ontologies in {config.ONTOLOGY_DIR.name}/ declare "
                         f"{len(classes)} class(es) and {len(properties)} object "
                         "propert(ies); both are needed to align relations to them.")

    # name, signature, path and iri of the combined ontology
    names = []
    for ontology in adding:
        names.append(ontology.name)
    names = unique_in_order(names)

    signatures = []
    for ontology in ontologies:
        signatures.append(ontology.signature)
    signature = hashlib.sha1("|".join(signatures).encode("utf-8")).hexdigest()

    if len(ontologies) == 1:
        path = ontologies[0].path
    else:
        path = config.ONTOLOGY_DIR

    if len(adding) == 1:
        iri = adding[0].iri
    else:
        iri = ""

    return Ontology(path=path, name=" + ".join(names), iri=iri,
                    signature=signature, classes=classes, properties=properties,
                    parts=list(ontologies))


# sort key of the entities by label
def label_of(entity):
    return entity.label


# adds the line of the class and then the lines of its children
def add_class_lines(entity, depth, children, lines):
    line = f"{'  ' * depth}{entity.label}"
    if entity.definition:
        line += f": {shorten(entity.definition)}"
    lines.append(line)

    for child in sorted(children.get(entity.iri, []), key=label_of):
        add_class_lines(child, depth + 1, children, lines)


# writes the classes as an indented tree, each one under its
# first named superclass, with its definition after a colon
def format_classes(ontology):
    children = {}
    roots = []

    # puts each class under its first known parent
    for entity in ontology.classes.values():
        parent = None
        for iri in entity.parents:
            if iri in ontology.classes:
                parent = iri
                break

        if parent is None:
            roots.append(entity)
        else:
            children.setdefault(parent, []).append(entity)

    lines = []
    for entity in sorted(roots, key=label_of):
        add_class_lines(entity, 0, children, lines)
    return "\n".join(lines)


# writes one line per property with its domain, range,
# inverse, parent and definition
def format_properties(ontology):
    lines = []
    for entity in sorted(ontology.properties.values(), key=label_of):
        details = []
        if entity.domain:
            details.append(f"from {ontology.describe(entity.domain)}")
        if entity.range:
            details.append(f"to {ontology.describe(entity.range)}")

        inverse = ontology.properties.get(entity.inverse)
        if inverse is not None:
            details.append(f"inverse of {inverse.label}")

        parent = ontology.find_parent_property(entity.iri)
        if parent is not None:
            details.append(f"under {parent.label}")

        line = entity.label
        if details:
            line += f" ({', '.join(details)})"
        if entity.definition:
            line += f": {shorten(entity.definition)}"
        lines.append(line)
    return "\n".join(lines)
