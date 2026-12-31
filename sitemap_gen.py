import xml.etree.ElementTree as ET
from xml.dom import minidom
from datetime import datetime

BASE_URL = "https://newyear-nengajo.web.app"
TODAY = datetime.now().strftime("%Y-%m-%d")

urls = [
    {"loc": BASE_URL,           "lastmod": TODAY, "priority": "1.0"},
    {"loc": BASE_URL + "/2027", "lastmod": TODAY, "priority": "0.8"},
    {"loc": BASE_URL + "/2027/how.html", "lastmod": TODAY, "priority": "0.5"},
    {"loc": BASE_URL + "/2025", "lastmod": TODAY, "priority": "0.8"},
    {"loc": BASE_URL + "/2020", "lastmod": TODAY, "priority": "0.8"},
]

# サイトマップXML生成


def generate_sitemap():
    # XMLの基本構造を作成
    urlset = ET.Element(
        "urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    for url in urls:
        url_element = ET.SubElement(urlset, "url")
        ET.SubElement(url_element, "loc").text = url["loc"]
        ET.SubElement(url_element, "lastmod").text = url["lastmod"]
        ET.SubElement(url_element, "changefreq").text = "year"
        ET.SubElement(url_element, "priority").text = url["priority"]

    # ElementTreeを文字列に変換
    rough_string = ET.tostring(urlset, encoding="utf-8")

    # minidomで整形
    reparsed = minidom.parseString(rough_string)
    pretty_xml = reparsed.toprettyxml(indent="  ")

    # ファイルに書き込み
    with open("public/sitemap.xml", "w", encoding="utf-8") as file:
        file.write(pretty_xml)

    print("サイトマップが public/sitemap.xml に生成されました")


if __name__ == "__main__":
    generate_sitemap()
