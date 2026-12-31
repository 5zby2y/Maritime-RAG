// Headless OpenS100-skia bridge CLI for Maritime-RAG:
//   1. export-s101 <fc_xml> <cell.000> <out.geojson>
//   2. inspect-s102 <file.h5>

#include <Coverage/Hdf5Coverage.h>
#include <FeatureCatalog/FeatureCatalogue.h>
#include <GeoMetryLibrary/GeoCommonFuc.h>
#include <GeoMetryLibrary/MBR.h>
#include <GISLibrary/ATTR.h>
#include <GISLibrary/R_FeatureRecord.h>
#include <GISLibrary/S101Cell.h>
#include <GISLibrary/SCompositeCurve.h>
#include <GISLibrary/SCurve.h>
#include <GISLibrary/SGeometry.h>
#include <GISLibrary/SMultiPoint.h>
#include <GISLibrary/SPoint.h>
#include <GISLibrary/SSurface.h>

#include <pugixml.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{
std::filesystem::path PathFromUtf8(const std::string& utf8)
{
    return std::filesystem::path(
        std::u8string(reinterpret_cast<const char8_t*>(utf8.data()), utf8.size()));
}

std::string JsonEscape(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s)
    {
        switch (c)
        {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20)
            {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                out += buf;
            }
            else
            {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    out.push_back('"');
    return out;
}

std::string FormatDouble(double v, int precision = 7)
{
    if (!std::isfinite(v))
    {
        return "null";
    }
    if (std::abs(v) < 1e-12)
    {
        v = 0.0;
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    std::string s = oss.str();
    if (s.find('.') != std::string::npos)
    {
        while (!s.empty() && s.back() == '0')
        {
            s.pop_back();
        }
        if (!s.empty() && s.back() == '.')
        {
            s.pop_back();
        }
    }
    return s;
}

struct LonLat
{
    double lon = 0.0;
    double lat = 0.0;
};

bool Unproject(double x, double y, LonLat& out)
{
    if (!std::isfinite(x) || !std::isfinite(y))
    {
        return false;
    }
    inverseProjection(x, y);
    if (!std::isfinite(x) || !std::isfinite(y) || x < -180.5 || x > 180.5 || y < -90.5 || y > 90.5)
    {
        return false;
    }
    out.lon = x;
    out.lat = y;
    return true;
}

void WriteCoordArray(std::ostream& os, const std::vector<LonLat>& pts, bool closeRing)
{
    os << '[';
    for (std::size_t i = 0; i < pts.size(); ++i)
    {
        if (i > 0)
        {
            os << ',';
        }
        os << '[' << FormatDouble(pts[i].lon) << ',' << FormatDouble(pts[i].lat) << ']';
    }
    if (closeRing && pts.size() >= 3)
    {
        const auto& first = pts.front();
        const auto& last = pts.back();
        if (std::abs(first.lon - last.lon) > 1e-9 || std::abs(first.lat - last.lat) > 1e-9)
        {
            os << ",[" << FormatDouble(first.lon) << ',' << FormatDouble(first.lat) << ']';
        }
    }
    os << ']';
}

std::vector<LonLat> ExtractCurvePoints(SAbstractCurve* curve)
{
    std::vector<LonLat> pts;
    if (!curve)
    {
        return pts;
    }
    const int n = curve->getNumPoint();
    pts.reserve(static_cast<std::size_t>(std::max(0, n)));
    for (int i = 0; i < n; ++i)
    {
        LonLat ll;
        if (Unproject(curve->GetX(i), curve->GetY(i), ll))
        {
            pts.push_back(ll);
        }
    }
    return pts;
}

struct BBox
{
    double minLon = std::numeric_limits<double>::infinity();
    double minLat = std::numeric_limits<double>::infinity();
    double maxLon = -std::numeric_limits<double>::infinity();
    double maxLat = -std::numeric_limits<double>::infinity();

    void Expand(double lon, double lat)
    {
        minLon = std::min(minLon, lon);
        minLat = std::min(minLat, lat);
        maxLon = std::max(maxLon, lon);
        maxLat = std::max(maxLat, lat);
    }

    bool Valid() const
    {
        return std::isfinite(minLon) && std::isfinite(minLat)
            && std::isfinite(maxLon) && std::isfinite(maxLat);
    }
};

struct GeometryExport
{
    std::string geomType;
    std::string geojson;
    bool hasSoundings = false;
    int soundingCount = 0;
    double soundingMin = 0.0;
    double soundingMax = 0.0;
};

bool ExportGeometry(SGeometry* geom, GeometryExport& out, BBox& bbox)
{
    if (!geom)
    {
        return false;
    }
    std::ostringstream os;
    switch (geom->GetType())
    {
    case SGeometryType::Point:
    {
        auto* pt = static_cast<SPoint*>(geom);
        LonLat ll;
        if (!Unproject(pt->GetX(), pt->GetY(), ll))
        {
            return false;
        }
        bbox.Expand(ll.lon, ll.lat);
        out.geomType = "Point";
        os << "{\"type\":\"Point\",\"coordinates\":["
           << FormatDouble(ll.lon) << ',' << FormatDouble(ll.lat) << "]}";
        out.geojson = os.str();
        return true;
    }
    case SGeometryType::MultiPoint:
    {
        auto* mp = static_cast<SMultiPoint*>(geom);
        const int n = mp->GetNumPoints();
        std::vector<std::tuple<double, double, double>> coords;
        coords.reserve(static_cast<std::size_t>(std::max(0, n)));
        double minZ = std::numeric_limits<double>::infinity();
        double maxZ = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i)
        {
            LonLat ll;
            if (!Unproject(mp->GetX(i), mp->GetY(i), ll))
            {
                continue;
            }
            bbox.Expand(ll.lon, ll.lat);
            const double z = mp->GetZ(i);
            coords.emplace_back(ll.lon, ll.lat, z);
            if (std::isfinite(z))
            {
                minZ = std::min(minZ, z);
                maxZ = std::max(maxZ, z);
            }
        }
        if (coords.empty())
        {
            return false;
        }
        out.geomType = "MultiPoint";
        out.hasSoundings = std::isfinite(minZ) && std::isfinite(maxZ);
        out.soundingCount = static_cast<int>(coords.size());
        out.soundingMin = out.hasSoundings ? minZ : 0.0;
        out.soundingMax = out.hasSoundings ? maxZ : 0.0;
        os << "{\"type\":\"MultiPoint\",\"coordinates\":[";
        for (std::size_t i = 0; i < coords.size(); ++i)
        {
            if (i > 0)
            {
                os << ',';
            }
            const auto& [lon, lat, z] = coords[i];
            os << '[' << FormatDouble(lon) << ',' << FormatDouble(lat);
            if (std::isfinite(z))
            {
                os << ',' << FormatDouble(z, 3);
            }
            os << ']';
        }
        os << "]}";
        out.geojson = os.str();
        return true;
    }
    case SGeometryType::Curve:
    {
        auto* curve = static_cast<SCurve*>(geom);
        auto pts = ExtractCurvePoints(curve);
        if (pts.size() < 2)
        {
            return false;
        }
        for (const auto& pt : pts)
        {
            bbox.Expand(pt.lon, pt.lat);
        }
        out.geomType = "LineString";
        os << "{\"type\":\"LineString\",\"coordinates\":";
        WriteCoordArray(os, pts, false);
        os << '}';
        out.geojson = os.str();
        return true;
    }
    case SGeometryType::CompositeCurve:
    {
        auto* cc = static_cast<SCompositeCurve*>(geom);
        std::vector<std::vector<LonLat>> lines;
        std::list<SCurve*> curves;
        cc->GetCurveList(curves);
        for (SCurve* sub : curves)
        {
            auto pts = ExtractCurvePoints(sub);
            if (pts.size() >= 2)
            {
                lines.push_back(std::move(pts));
            }
        }
        if (lines.empty())
        {
            auto pts = ExtractCurvePoints(cc);
            if (pts.size() >= 2)
            {
                lines.push_back(std::move(pts));
            }
        }
        if (lines.empty())
        {
            return false;
        }
        for (const auto& line : lines)
        {
            for (const auto& pt : line)
            {
                bbox.Expand(pt.lon, pt.lat);
            }
        }
        if (lines.size() == 1)
        {
            out.geomType = "LineString";
            os << "{\"type\":\"LineString\",\"coordinates\":";
            WriteCoordArray(os, lines[0], false);
            os << '}';
        }
        else
        {
            out.geomType = "MultiLineString";
            os << "{\"type\":\"MultiLineString\",\"coordinates\":[";
            for (std::size_t i = 0; i < lines.size(); ++i)
            {
                if (i > 0)
                {
                    os << ',';
                }
                WriteCoordArray(os, lines[i], false);
            }
            os << "]}";
        }
        out.geojson = os.str();
        return true;
    }
    case SGeometryType::Surface:
    {
        auto* surf = static_cast<SSurface*>(geom);
        std::vector<std::vector<LonLat>> rings;

        // Prefer outer ring + holes when available; fall back to flat parts array
        if (auto* outer = surf->GetOuterRing())
        {
            auto outerPts = ExtractCurvePoints(outer);
            if (outerPts.size() >= 3)
            {
                rings.push_back(std::move(outerPts));
                const int holes = surf->getHoleCount();
                for (int h = 0; h < holes; ++h)
                {
                    auto holePts = ExtractCurvePoints(surf->getHole(h));
                    if (holePts.size() >= 3)
                    {
                        rings.push_back(std::move(holePts));
                    }
                }
            }
        }
        if (rings.empty() && surf->GetNumPart() > 0)
        {
            const int numParts = surf->GetNumPart();
            for (int p = 0; p < numParts; ++p)
            {
                const int start = surf->getPart(p);
                const int count = surf->GetNumPointPerPart(p);
                if (start < 0 || count < 3)
                {
                    continue;
                }
                std::vector<LonLat> ring;
                ring.reserve(static_cast<std::size_t>(count));
                for (int k = 0; k < count; ++k)
                {
                    LonLat ll;
                    if (Unproject(surf->GetX(start + k), surf->GetY(start + k), ll))
                    {
                        ring.push_back(ll);
                    }
                }
                if (ring.size() >= 3)
                {
                    rings.push_back(std::move(ring));
                }
            }
        }
        if (rings.empty())
        {
            return false;
        }
        for (const auto& ring : rings)
        {
            for (const auto& pt : ring)
            {
                bbox.Expand(pt.lon, pt.lat);
            }
        }
        out.geomType = "Polygon";
        os << "{\"type\":\"Polygon\",\"coordinates\":[";
        for (std::size_t i = 0; i < rings.size(); ++i)
        {
            if (i > 0)
            {
                os << ',';
            }
            WriteCoordArray(os, rings[i], true);
        }
        os << "]}";
        out.geojson = os.str();
        return true;
    }
    default:
        return false;
    }
}

std::map<std::string, std::vector<std::string>> ExtractAttributes(
    S101Cell& cell, FeatureCatalogue& fc, R_FeatureRecord* feature)
{
    std::map<std::string, std::vector<std::string>> result;
    auto attrs = feature->GetAllAttributes();
    // 1-indexed parent prefix table mirroring S101Cell::SaveAttribute (index 0 = root "")
    std::vector<std::string> prefixes;
    prefixes.reserve(attrs.size() + 1);
    prefixes.emplace_back("");

    for (ATTR* attr : attrs)
    {
        if (!attr)
        {
            prefixes.emplace_back("");
            continue;
        }
        const std::string code = pugi::as_utf8(cell.m_dsgir.GetAttributeCode(attr->m_natc));
        std::string parentPrefix;
        if (attr->m_paix >= 0 && static_cast<std::size_t>(attr->m_paix) < prefixes.size())
        {
            parentPrefix = prefixes[static_cast<std::size_t>(attr->m_paix)];
        }
        const std::string fullKey = parentPrefix.empty() ? code : (parentPrefix + "." + code);
        prefixes.push_back(fullKey);

        auto* sa = fc.GetSimpleAttribute(code);
        if (sa)
        {
            std::string value;
            if (sa->GetValueType() == FCD::S100_CD_AttributeValueType::enumeration)
            {
                const int enumCode = static_cast<int>(std::wcstol(attr->m_atvl.c_str(), nullptr, 10));
                if (auto* listed = sa->GetListedValue(enumCode))
                {
                    value = listed->GetLabel();
                }
                else
                {
                    value = pugi::as_utf8(attr->m_atvl);
                }
            }
            else
            {
                value = pugi::as_utf8(attr->m_atvl);
            }
            if (!value.empty())
            {
                result[fullKey].push_back(value);
            }
        }
    }
    return result;
}

int CmdExportS101(const std::string& fcPathStr, const std::string& cellPathStr, const std::string& outPathStr)
{
    FeatureCatalogue fc;
    if (!fc.Read(fcPathStr))
    {
        std::cerr << "{\"ok\":false,\"error\":\"Failed to read FeatureCatalogue\"}\n";
        return 1;
    }

    const auto cellPath = PathFromUtf8(cellPathStr);
    S101Cell cell(&fc);
    if (!cell.Open(cellPath.wstring()))
    {
        std::cerr << "{\"ok\":false,\"error\":\"Failed to open S-101 cell\"}\n";
        return 1;
    }

    const std::string cellId = cellPath.stem().string();
    const std::string fileName = cellPath.filename().string();
    const std::string datasetTitle = cell.GetDatasetTitleToString();
    const std::string edition = cell.GetDatasetEditionToString();
    const std::string refDate = cell.GetDatasetReferenceDataToString();
    const std::string productId = cell.GetProductIdentifierToString();

    const bool writeToStdout = (outPathStr == "-");
    std::ofstream fileOut;
    if (!writeToStdout)
    {
        const auto outPath = PathFromUtf8(outPathStr);
        std::error_code ec;
        if (outPath.has_parent_path())
        {
            std::filesystem::create_directories(outPath.parent_path(), ec);
        }
        fileOut.open(outPath, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!fileOut.is_open())
        {
            const int err = errno;
            std::cerr << "{\"ok\":false,\"error\":\"Failed to create output GeoJSON file\",\"errno\":" << err
                      << ",\"detail\":" << JsonEscape(std::strerror(err))
                      << ",\"path\":" << JsonEscape(outPathStr) << "}\n";
            return 1;
        }
    }
    std::ostream& out = writeToStdout ? std::cout : static_cast<std::ostream&>(fileOut);

    std::map<std::string, int> typeCounts;
    int exportedCount = 0;
    int skippedNoGeom = 0;
    BBox bbox;

    // Collect serialized feature entries first so metadata can include accurate counts and bounds
    std::vector<std::string> featureJsons;
    const auto& features = cell.GetVecFeature();
    featureJsons.reserve(features.size());

    for (R_FeatureRecord* fr : features)
    {
        if (!fr)
        {
            continue;
        }
        GeometryExport geomExp;
        if (!ExportGeometry(fr->geometry, geomExp, bbox))
        {
            skippedNoGeom++;
            continue;
        }
        const std::string code = pugi::as_utf8(cell.GetFeatureTypeCodeByID(fr->GetRCID()));
        typeCounts[code]++;
        exportedCount++;

        auto attrs = ExtractAttributes(cell, fc, fr);

        std::ostringstream fj;
        fj << "{\"type\":\"Feature\",\"id\":" << JsonEscape(cellId + ":" + std::to_string(fr->GetRCID()))
           << ",\"properties\":{\"cell_id\":" << JsonEscape(cellId)
           << ",\"rcid\":" << fr->GetRCID()
           << ",\"feature_code\":" << JsonEscape(code)
           << ",\"geometry_type\":" << JsonEscape(geomExp.geomType);

        if (geomExp.hasSoundings)
        {
            fj << ",\"sounding_count\":" << geomExp.soundingCount
               << ",\"sounding_min_m\":" << FormatDouble(geomExp.soundingMin, 3)
               << ",\"sounding_max_m\":" << FormatDouble(geomExp.soundingMax, 3);
        }

        // Write attributes map
        fj << ",\"attributes\":{";
        bool firstAttr = true;
        for (const auto& [k, vals] : attrs)
        {
            if (!firstAttr)
            {
                fj << ',';
            }
            firstAttr = false;
            fj << JsonEscape(k) << ':';
            if (vals.size() == 1)
            {
                fj << JsonEscape(vals[0]);
            }
            else
            {
                fj << '[';
                for (std::size_t vi = 0; vi < vals.size(); ++vi)
                {
                    if (vi > 0)
                    {
                        fj << ',';
                    }
                    fj << JsonEscape(vals[vi]);
                }
                fj << ']';
            }
        }
        fj << "}},\"geometry\":" << geomExp.geojson << '}';
        featureJsons.push_back(fj.str());
    }

    out << "{\"type\":\"FeatureCollection\",\"metadata\":{"
        << "\"cell_id\":" << JsonEscape(cellId)
        << ",\"file_name\":" << JsonEscape(fileName)
        << ",\"dataset_title\":" << JsonEscape(datasetTitle)
        << ",\"edition\":" << JsonEscape(edition)
        << ",\"reference_date\":" << JsonEscape(refDate)
        << ",\"product_id\":" << JsonEscape(productId)
        << ",\"bounds\":";
    if (bbox.Valid())
    {
        out << '[' << FormatDouble(bbox.minLon) << ',' << FormatDouble(bbox.minLat) << ','
            << FormatDouble(bbox.maxLon) << ',' << FormatDouble(bbox.maxLat) << ']';
    }
    else
    {
        out << "null";
    }
    out << ",\"total_feature_records\":" << features.size()
        << ",\"exported_features\":" << exportedCount
        << ",\"skipped_no_geometry\":" << skippedNoGeom
        << ",\"feature_type_counts\":{";
    bool firstType = true;
    for (const auto& [k, v] : typeCounts)
    {
        if (!firstType)
        {
            out << ',';
        }
        firstType = false;
        out << JsonEscape(k) << ':' << v;
    }
    out << "}},\"features\":[\n";
    for (std::size_t i = 0; i < featureJsons.size(); ++i)
    {
        if (i > 0)
        {
            out << ",\n";
        }
        out << featureJsons[i];
    }
    out << "\n]}\n";
    if (!writeToStdout)
    {
        fileOut.close();
        std::cout << "{\"ok\":true,\"cell_id\":" << JsonEscape(cellId)
                  << ",\"product_id\":" << JsonEscape(productId)
                  << ",\"bounds\":";
        if (bbox.Valid())
        {
            std::cout << '[' << FormatDouble(bbox.minLon) << ',' << FormatDouble(bbox.minLat) << ','
                      << FormatDouble(bbox.maxLon) << ',' << FormatDouble(bbox.maxLat) << ']';
        }
        else
        {
            std::cout << "null";
        }
        std::cout << ",\"exported_features\":" << exportedCount
                  << ",\"skipped_no_geometry\":" << skippedNoGeom
                  << ",\"unique_feature_types\":" << typeCounts.size()
                  << ",\"output\":" << JsonEscape(outPathStr) << "}\n";
    }
    return 0;
}

int CmdInspectS102(const std::string& h5PathStr)
{
    try
    {
        auto cov = s100::coverage::Hdf5Coverage::open(PathFromUtf8(h5PathStr));
        const auto& ds = cov->dataset();
        std::cout << "{\"ok\":true,\"name\":" << JsonEscape(ds.name)
                  << ",\"product_id\":" << JsonEscape(ds.productId)
                  << ",\"product_specification\":" << JsonEscape(ds.productSpecification)
                  << ",\"bounds\":[" << FormatDouble(ds.bounds.minLon) << ','
                  << FormatDouble(ds.bounds.minLat) << ','
                  << FormatDouble(ds.bounds.maxLon) << ','
                  << FormatDouble(ds.bounds.maxLat) << ']'
                  << ",\"features\":[";
        for (std::size_t i = 0; i < ds.features.size(); ++i)
        {
            if (i > 0)
            {
                std::cout << ',';
            }
            const auto& f = ds.features[i];
            std::cout << "{\"id\":" << JsonEscape(f.id)
                      << ",\"code\":" << JsonEscape(f.code)
                      << ",\"cols\":" << f.grid.cols
                      << ",\"rows\":" << f.grid.rows
                      << ",\"origin_lon\":" << FormatDouble(f.grid.originLon, 8)
                      << ",\"origin_lat\":" << FormatDouble(f.grid.originLat, 8)
                      << ",\"spacing_lon\":" << FormatDouble(f.grid.spacingLon, 8)
                      << ",\"spacing_lat\":" << FormatDouble(f.grid.spacingLat, 8)
                      << ",\"time_groups\":" << f.timeGroups.size()
                      << ",\"components\":[";
            for (std::size_t c = 0; c < f.components.size(); ++c)
            {
                if (c > 0)
                {
                    std::cout << ',';
                }
                std::cout << "{\"name\":" << JsonEscape(f.components[c].name)
                          << ",\"fill_value\":" << FormatDouble(f.components[c].fillValue, 4) << '}';
            }
            std::cout << "]}";
        }
        std::cout << "]}\n";
        return 0;
    }
    catch (const std::exception& ex)
    {
        std::cerr << "{\"ok\":false,\"error\":" << JsonEscape(ex.what()) << "}\n";
        return 1;
    }
}
} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage:\n"
                  << "  opens100_bridge export-s101 <fc_xml> <cell.000> <out.geojson>\n"
                  << "  opens100_bridge inspect-s102 <file.h5>\n";
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "export-s101" && argc == 5)
    {
        return CmdExportS101(argv[2], argv[3], argv[4]);
    }
    if (cmd == "inspect-s102" && argc == 3)
    {
        return CmdInspectS102(argv[2]);
    }
    std::cerr << "{\"ok\":false,\"error\":\"Invalid arguments\"}\n";
    return 2;
}
