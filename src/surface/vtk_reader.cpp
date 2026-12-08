#include "vtk_reader.h"
 
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>
 
namespace sw {
namespace {
 
bool hostIsLittleEndian() {
    const std::uint16_t one = 1;
    unsigned char first;
    std::memcpy(&first, &one, 1);
    return first == 1;
}
 
// Decode one big-endian value of type T from `bytes`.
template <typename T>
T readBigEndian(const unsigned char *bytes) {
    unsigned char buf[sizeof(T)];
    if (hostIsLittleEndian()) {
        for (std::size_t i = 0; i < sizeof(T); ++i)
            buf[i] = bytes[sizeof(T) - 1 - i];
    } else {
        std::memcpy(buf, bytes, sizeof(T));
    }
    T value;
    std::memcpy(&value, buf, sizeof(T));
    return value;
}
 
enum class VtkType {
    Float,
    Double,
    Int,
    UInt
};
 
VtkType parseType(const std::string &t) {
    if (t == "float")
        return VtkType::Float;
    if (t == "double")
        return VtkType::Double;
    if (t == "int")
        return VtkType::Int;
    if (t == "unsigned_int")
        return VtkType::UInt;
    throw std::runtime_error("unsupported VTK data type: " + t);
}
 
std::size_t typeSize(VtkType t) {
    return t == VtkType::Double ? 8 : 4;
}
 
// Next non-blank header line (CR stripped). Returns false at end of file.
bool readHeaderLine(std::istream &in, std::string &line) {
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.find_first_not_of(" \t") != std::string::npos)
            return true;
    }
    return false;
}
 
// Read `count` values of the given VTK type. They are converted to double and
// appended to *out. With out == nullptr the values are skipped.
void readValues(
    std::istream &in, bool binary, const std::string &typeName, std::size_t count, std::vector<double> *out
) {
    const VtkType type = parseType(typeName);
 
    if (!binary) {
        for (std::size_t i = 0; i < count; ++i) {
            double v;
            if (!(in >> v))
                throw std::runtime_error("ASCII VTK data ended early");
            if (out)
                out->push_back(v);
        }
        return;
    }
 
    const std::size_t size = typeSize(type);
    if (!out) {
        in.ignore(static_cast<std::streamsize>(count * size));
        if (in.gcount() != static_cast<std::streamsize>(count * size))
            throw std::runtime_error("VTK file ended inside a data block");
        return;
    }
 
    std::vector<unsigned char> raw(count * size);
    in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (static_cast<std::size_t>(in.gcount()) != raw.size())
        throw std::runtime_error("VTK file ended inside a data block");
 
    out->reserve(out->size() + count);
    for (std::size_t i = 0; i < count; ++i) {
        const unsigned char *p = raw.data() + i * size;
        switch (type) {
        case VtkType::Float:
            out->push_back(readBigEndian<float>(p));
            break;
        case VtkType::Double:
            out->push_back(readBigEndian<double>(p));
            break;
        case VtkType::Int:
            out->push_back(readBigEndian<std::int32_t>(p));
            break;
        case VtkType::UInt:
            out->push_back(readBigEndian<std::uint32_t>(p));
            break;
        }
    }
}
 
} // namespace
 
ParticleSet readVtkPoints(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open " + path);
 
    std::string line;
    if (!std::getline(in, line) || line.rfind("# vtk DataFile", 0) != 0)
        throw std::runtime_error(path + " is not a legacy VTK file");
    std::getline(in, line); // title line (free text)
 
    if (!readHeaderLine(in, line))
        throw std::runtime_error("truncated VTK header");
    bool binary;
    if (line == "BINARY")
        binary = true;
    else if (line == "ASCII")
        binary = false;
    else
        throw std::runtime_error("expected BINARY or ASCII, got: " + line);
 
    ParticleSet set;
    set.positions.resize(3, 0);
    set.velocities.resize(3, 0);
 
    bool foundPoints = false;
    bool inPointData = false; // arrays are only stored from POINT_DATA, not CELL_DATA
 
    // Store an array under its name if it is one we use.
    auto store = [&](const std::string &name, std::size_t comps, const std::vector<double> &v) {
        if (!inPointData)
            return;
        if (name == "density" && comps == 1) {
            set.densities = Eigen::Map<const Eigen::VectorXd>(v.data(), static_cast<Eigen::Index>(v.size()));
        } else if (name == "velocity" && comps == 3) {
            // Interleaved x y z per particle == column-major 3 x n.
            set.velocities = Eigen::Map<const Eigen::Matrix3Xd>(v.data(), 3, static_cast<Eigen::Index>(v.size() / 3));
        }
    };
 
    while (readHeaderLine(in, line)) {
        std::istringstream ss(line);
        std::string keyword;
        ss >> keyword;
 
        if (keyword == "DATASET") {
            // UNSTRUCTURED_GRID (SPlisHSPlasH). Nothing to do.
        } else if (keyword == "POINTS") {
            std::size_t n;
            std::string type;
            ss >> n >> type;
            std::vector<double> v;
            readValues(in, binary, type, n * 3, &v);
            set.positions = Eigen::Map<const Eigen::Matrix3Xd>(v.data(), 3, static_cast<Eigen::Index>(n));
            foundPoints = true;
        } else if (keyword == "CELLS") {
            std::size_t n, m;
            ss >> n >> m;
            readValues(in, binary, "int", m, nullptr);
        } else if (keyword == "CELL_TYPES") {
            std::size_t n;
            ss >> n;
            readValues(in, binary, "int", n, nullptr);
        } else if (keyword == "POINT_DATA") {
            inPointData = true;
        } else if (keyword == "CELL_DATA") {
            inPointData = false;
        } else if (keyword == "SCALARS") {
            std::string name, type;
            std::size_t comps = 1;
            ss >> name >> type >> comps;
            std::string table;
            if (!readHeaderLine(in, table) || table.rfind("LOOKUP_TABLE", 0) != 0)
                throw std::runtime_error("expected LOOKUP_TABLE after SCALARS " + name);
            const std::size_t count = (inPointData ? static_cast<std::size_t>(set.positions.cols()) : 0) * comps;
            std::vector<double> v;
            readValues(in, binary, type, count, &v);
            store(name, comps, v);
        } else if (keyword == "FIELD") {
            std::string fieldName;
            std::size_t arrays;
            ss >> fieldName >> arrays;
            for (std::size_t a = 0; a < arrays; ++a) {
                std::string arrayLine;
                if (!readHeaderLine(in, arrayLine))
                    throw std::runtime_error("FIELD ended early");
                std::istringstream as(arrayLine);
                std::string name, type;
                std::size_t comps, tuples;
                as >> name >> comps >> tuples >> type;
                std::vector<double> v;
                readValues(in, binary, type, comps * tuples, &v);
                store(name, comps, v);
            }
        } else {
            throw std::runtime_error("unsupported VTK keyword: " + keyword);
        }
    }
 
    if (!foundPoints)
        throw std::runtime_error("no POINTS section in " + path);
    if (set.densities.size() != 0 && set.densities.size() != set.positions.cols())
        throw std::runtime_error("density count does not match particle count");
    if (set.velocities.cols() != 0 && set.velocities.cols() != set.positions.cols())
        throw std::runtime_error("velocity count does not match particle count");
    return set;
}
 
} // namespace sw