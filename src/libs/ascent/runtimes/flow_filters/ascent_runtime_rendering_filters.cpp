//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other Ascent
// Project developers. See top-level LICENSE AND COPYRIGHT files for dates and
// other details. No copyright assignment is required to contribute to Ascent.
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//


//-----------------------------------------------------------------------------
///
/// file: ascent_runtime_rendering_filters.cpp
///
//-----------------------------------------------------------------------------

#include "ascent_runtime_rendering_filters.hpp"

//-----------------------------------------------------------------------------
// thirdparty includes
//-----------------------------------------------------------------------------

// conduit includes
#include <conduit.hpp>
#include <conduit_relay.hpp>
#include <conduit_blueprint.hpp>
#include <conduit_fmt/conduit_fmt.h>

//-----------------------------------------------------------------------------
// ascent includes
//-----------------------------------------------------------------------------
#include <ascent_logging.hpp>
#include <ascent_metadata.hpp>
#include <ascent_string_utils.hpp>
#include <ascent_data_object.hpp>
#include <ascent_runtime_param_check.hpp>
#include <ascent_runtime_utils.hpp>
#include <ascent_web_interface.hpp> // -- for web_client_root_directory()
#include <ascent_resources.hpp>
#include <flow_graph.hpp>
#include <flow_workspace.hpp>

// mpi
#ifdef ASCENT_MPI_ENABLED
#include <mpi.h>
#endif

#if defined(ASCENT_VISKORES_ENABLED)
#include <ascent_vtkh_collection.hpp>
#include <vtkh/vtkh.hpp>
#include <vtkh/DataSet.hpp>
#include <vtkh/rendering/RayTracer.hpp>
#include <vtkh/rendering/Scene.hpp>
#include <vtkh/rendering/MeshRenderer.hpp>
#include <vtkh/rendering/PointRenderer.hpp>
#include <vtkh/rendering/TextAnnotation.hpp>
#include <vtkh/rendering/VolumeRenderer.hpp>
#include <vtkh/rendering/AutoCamera.hpp>
#include <viskores/cont/DataSet.h>

#include <ascent_runtime_conduit_to_viskores_parsing.hpp>
#include <ascent_runtime_vtkh_utils.hpp>
#endif

#include <stdio.h>

using namespace conduit;
using namespace std;

using namespace flow;

//-----------------------------------------------------------------------------
// -- begin ascent:: --
//-----------------------------------------------------------------------------
namespace ascent
{

//-----------------------------------------------------------------------------
// -- begin ascent::runtime --
//-----------------------------------------------------------------------------
namespace runtime
{

//-----------------------------------------------------------------------------
// -- begin ascent::runtime::filters --
//-----------------------------------------------------------------------------
namespace filters
{

//-----------------------------------------------------------------------------
// -- begin ascent::runtime::filters::detail --
//-----------------------------------------------------------------------------
namespace detail
{

void color_table_schema(conduit::Node &param_schema) {
    param_schema["type"] = "object";
    param_schema["additionalProperties"] = false;

    string_schema(param_schema["properties/name"]);
    bool_schema(param_schema["properties/reverse"]);
    string_schema(param_schema["properties/annotation"]);
    string_schema(param_schema["properties/discrete"]);

    conduit::Node solid_array_item_schema;
    conduit::Node solid_array_schema;
    array_schema(solid_array_schema, number_schema(solid_array_item_schema), 3, 4);

    conduit::Node solid_string_schema;
    string_schema(solid_string_schema);

    conduit::Node &solid_schema = param_schema["properties/solid"];
    solid_schema.reset();
    solid_schema["oneOf"].append().set(solid_array_schema);
    solid_schema["oneOf"].append().set(solid_string_schema);

    // --- Control Points ---
    {
        conduit::Node &control_points_schema = param_schema["properties/control_points"];

        // Compressed control points (object format) can be provided either as:
        // - {r,g,b,(a),position} arrays
        // - {hex,(a),position} arrays
        // These are mutually exclusive.

        conduit::Node &cp_compressed_rgb_schema = control_points_schema["oneOf"].append();
        cp_compressed_rgb_schema["type"] = "object";
        cp_compressed_rgb_schema["additionalProperties"] = false;
        ignore_schema(cp_compressed_rgb_schema["properties/r"]);
        ignore_schema(cp_compressed_rgb_schema["properties/g"]);
        ignore_schema(cp_compressed_rgb_schema["properties/b"]);
        ignore_schema(cp_compressed_rgb_schema["properties/a"]);
        ignore_schema(cp_compressed_rgb_schema["properties/position"]);
        cp_compressed_rgb_schema["constraints/forbid"].append() = "hex";
        cp_compressed_rgb_schema["constraints/forbid"].append() = "type";
        cp_compressed_rgb_schema["constraints/forbid"].append() = "alpha";
        cp_compressed_rgb_schema["constraints/forbid"].append() = "color";

        conduit::Node &cp_compressed_hex_schema = control_points_schema["oneOf"].append();
        cp_compressed_hex_schema["type"] = "object";
        cp_compressed_hex_schema["additionalProperties"] = false;
        ignore_schema(cp_compressed_hex_schema["properties/hex"]);
        ignore_schema(cp_compressed_hex_schema["properties/a"]);
        ignore_schema(cp_compressed_hex_schema["properties/position"]);
        cp_compressed_hex_schema["constraints/forbid"].append() = "r";
        cp_compressed_hex_schema["constraints/forbid"].append() = "g";
        cp_compressed_hex_schema["constraints/forbid"].append() = "b";
        cp_compressed_hex_schema["constraints/forbid"].append() = "type";
        cp_compressed_hex_schema["constraints/forbid"].append() = "alpha";
        cp_compressed_hex_schema["constraints/forbid"].append() = "color";

        conduit::Node cp_list_item_schema;
        cp_list_item_schema["type"] = "object";
        cp_list_item_schema["additionalProperties"] = false;
        ignore_schema(cp_list_item_schema["properties/type"]);
        ignore_schema(cp_list_item_schema["properties/alpha"]);
        ignore_schema(cp_list_item_schema["properties/color"]);
        ignore_schema(cp_list_item_schema["properties/position"]);
        cp_list_item_schema["constraints/forbid"].append() = "r";
        cp_list_item_schema["constraints/forbid"].append() = "g";
        cp_list_item_schema["constraints/forbid"].append() = "b";
        cp_list_item_schema["constraints/forbid"].append() = "hex";
        cp_list_item_schema["constraints/forbid"].append() = "a";

        array_schema(control_points_schema["oneOf"].append(), cp_list_item_schema);
    }

    param_schema["constraints/exclusiveChildren"].append() = "solid";
    param_schema["constraints/exclusiveChildren"].append() = "control_points";
    param_schema["constraints/allowNoneInExclusiveGroup"] = true;
}

void text_alignment_schema(conduit::Node &schema,
                           const std::vector<std::string> &string_values)
{
    schema.reset();
    string_enum_schema(schema["oneOf"].append(), string_values);
    number_schema(schema["oneOf"].append(), false, -1, 1);
}

void text_annotations_schema(conduit::Node &schema)
{
    schema.reset();

    conduit::Node &off_schema = schema["oneOf"].append();
    string_enum_schema(off_schema, {"false"});

    conduit::Node number_item_schema;
    number_schema(number_item_schema);

    conduit::Node position_schema;
    array_schema(position_schema, number_item_schema, 2, 3);


    conduit::Node color_item_schema;
    number_schema(color_item_schema, false, 0, 1);

    conduit::Node color_schema;
    array_schema(color_schema, color_item_schema, 3, 4);

    conduit::Node annotation_schema;
    annotation_schema["type"] = "object";
    annotation_schema["additionalProperties"] = false;
    string_schema(annotation_schema["properties/text"], 1);
    annotation_schema["properties/position"].set(position_schema);
    number_schema(annotation_schema["properties/scale"], false, std::numeric_limits<int>::lowest(), std::numeric_limits<int>::max(), 0);
    number_schema(annotation_schema["properties/angle"]);
    text_alignment_schema(annotation_schema["properties/horizontal_alignment"], {"left", "center", "hcenter", "right"});
    text_alignment_schema(annotation_schema["properties/vertical_alignment"], {"bottom", "center", "vcenter", "top"});
    annotation_schema["properties/color"].set(color_schema);
    annotation_schema["required"].append() = "text";

    array_schema(schema["oneOf"].append(), annotation_schema);
}

void time_annotation_schema(conduit::Node &schema)
{
    schema.reset();

    bool_schema(schema["oneOf"].append());

    conduit::Node position_item_schema;
    number_schema(position_item_schema);

    conduit::Node position_schema;
    array_schema(position_schema, position_item_schema, 2, 2);

    conduit::Node color_item_schema;
    number_schema(color_item_schema, false, 0, 1);

    conduit::Node color_schema;
    array_schema(color_schema, color_item_schema, 3, 4);

    conduit::Node options_schema;
    options_schema["type"] = "object";
    options_schema["additionalProperties"] = false;
    options_schema["properties/position"].set(position_schema);
    number_schema(options_schema["properties/start_time"]);
    number_schema(options_schema["properties/end_time"]);
    options_schema["properties/color"].set(color_schema);
    options_schema["constraints/dependencies/start_time"].append() = "end_time";

    schema["oneOf"].append().set(options_schema);
}

void viskores_bounds_to_conduit_node(const viskores::Bounds &bounds,
                                 conduit::Node &res)
{
    res["xmin"] = bounds.X.Min;
    res["xmax"] = bounds.X.Max;
    res["ymin"] = bounds.Y.Min;
    res["ymax"] = bounds.Y.Max;
    res["zmin"] = bounds.Z.Min;
    res["zmax"] = bounds.Z.Max;
}

void conduit_node_to_viskores_bounds(const conduit::Node &bounds,
                                 viskores::Bounds &res)
{
    res.X.Min = bounds["xmin"].to_float64();
    res.X.Max = bounds["xmax"].to_float64();
    res.Y.Min = bounds["ymin"].to_float64();
    res.Y.Max = bounds["ymax"].to_float64();
    res.Z.Min = bounds["zmin"].to_float64();
    res.Z.Max = bounds["zmax"].to_float64();
}


// A simple container to create registry entries for
// renderer and the data set it renders. Without this,
// pipeline results (data sets) would be deleted before
// the Scene can be executed.
//
class RendererContainer
{
protected:
  std::string m_key;
  flow::Registry *m_registry;
  // make sure the data set we need does not get deleted
  // out from under us, which will happen
  std::shared_ptr<VTKHCollection> m_collection;
  std::string m_topo_name;
  bool m_valid;
  // we have to keep the data object that spit out
  // the vtkh collection we are rendering since
  // this could be a temporary result created by a
  // pipeline. If we dont' keep it, then it will
  // be freed before we can render it
  DataObject m_data;
public:
  
  RendererContainer()
   : m_valid(false)
  {};
  
  RendererContainer(std::string key,
                    flow::Registry *r,
                    vtkh::Renderer *renderer,
                    std::shared_ptr<VTKHCollection> collection,
                    std::string topo_name,
                    DataObject &data_object)
    : m_key(key),
      m_registry(r),
      m_collection(collection),
      m_topo_name(topo_name),
      m_valid(true),
      m_data(data_object)
  {
    // we have to keep around the dataset so we bring the
    // whole collection with us
    vtkh::DataSet &data = m_collection->dataset_by_topology(m_topo_name);
    renderer->SetInput(&data);
    m_registry->add<vtkh::Renderer>(m_key,renderer,1);
  }

  bool is_valid()
  {
    return m_valid;
  }
  
  std::string topology_name()
  {
    return m_topo_name;
  }

  vtkh::Renderer *
  fetch_renderer()
  {
    return m_registry->fetch<vtkh::Renderer>(m_key);
  }

  ~RendererContainer()
  {
    // we reset the registry in the runtime
    // which will automatically delete this pointer
    // m_registry->consume(m_key);
  }
};


class AscentScene
{
protected:
  int m_renderer_count;
  flow::Registry *m_registry;
  std::vector<std::string> m_active_topos;
  AscentScene() {};
public:

  AscentScene(flow::Registry *r)
    : m_registry(r),
      m_renderer_count(0)
  {}

  ~AscentScene()
  {}

  void add_renderer_container(RendererContainer *container)
  {
    std::string topo = container->topology_name();

    auto it = std::find(m_active_topos.begin(),m_active_topos.end(),topo);
    if( it == m_active_topos.end())
    {
      m_active_topos.push_back(topo);
    }

    ostringstream oss;
    oss << "key_" << m_renderer_count;
    m_registry->add<RendererContainer>(oss.str(),container,1);

    m_renderer_count++;
  }

  void execute(std::vector<vtkh::Render> &renders)
  {
    // we know the active topos now.

    vtkh::Scene scene;
    for(int i = 0; i < m_renderer_count; i++)
    {
      ostringstream oss;
      oss << "key_" << i;
      vtkh::Renderer * r = m_registry->fetch<RendererContainer>(oss.str())->fetch_renderer();
      scene.AddRenderer(r);
    }

    size_t num_renders = renders.size();
    for(size_t i = 0; i < num_renders; ++i)
    {
      scene.AddRender(renders[i]);
    }

    scene.Render();

    for(int i=0; i < m_renderer_count; i++)
    {
        ostringstream oss;
        oss << "key_" << i;
        m_registry->consume(oss.str());
    }
  }

  const std::vector<std::string> &
  active_topologies()
  {
      return m_active_topos;
  }

}; // Ascent Scene

//-----------------------------------------------------------------------------

float
parse_annotation_float(const conduit::Node &node)
{
  return node.to_float32();
}

//-----------------------------------------------------------------------------

std::vector<float>
parse_annotation_float_array(const conduit::Node &node)
{
  std::vector<float> values;
  if(node.dtype().is_number())
  {
    conduit::Node n;
    node.to_float32_array(n);
    const float32 *data = n.as_float32_ptr();
    const int num_elements = n.dtype().number_of_elements();
    values.assign(data, data + num_elements);
  }
  else
  {
    const int num_children = node.number_of_children();
    values.reserve(num_children);
    for(int i = 0; i < num_children; ++i)
    {
      values.push_back(node.child(i).to_float32());
    }
  }

  return values;
}

//-----------------------------------------------------------------------------

float
parse_horizontal_text_alignment(const conduit::Node &node)
{
  if(node.dtype().is_string())
  {
    const std::string value = node.as_string();
    if(value == "left")
    {
      return -1.f;
    }
    else if(value == "center" || value == "hcenter")
    {
      return 0.f;
    }
    else if(value == "right")
    {
      return 1.f;
    }
  }

  return parse_annotation_float(node);
}

//-----------------------------------------------------------------------------

float
parse_vertical_text_alignment(const conduit::Node &node)
{
  if(node.dtype().is_string())
  {
    const std::string value = node.as_string();
    if(value == "bottom")
    {
      return -1.f;
    }
    else if(value == "center" || value == "vcenter")
    {
      return 0.f;
    }
    else if(value == "top")
    {
      return 1.f;
    }
  }

  return parse_annotation_float(node);
}

//-----------------------------------------------------------------------------

std::vector<vtkh::TextAnnotation>
parse_text_annotations(const conduit::Node &text_annotations_node)
{
  std::vector<vtkh::TextAnnotation> text_annotations;
  for(int i = 0; i < text_annotations_node.number_of_children(); ++i)
  {
    const conduit::Node &annotation_node = text_annotations_node.child(i);
    vtkh::TextAnnotation annotation;
    annotation.m_position = viskores::Vec3f_32(-0.95f, 0.90f, 0.f);
    annotation.m_vertical_alignment = 1.f;

    annotation.m_text = annotation_node["text"].as_string();

    if(annotation_node.has_path("position"))
    {
      const conduit::Node &position_node = annotation_node["position"];
      const std::vector<float> position = parse_annotation_float_array(position_node);
      annotation.m_position_type = position.size() == 3
        ? vtkh::TextAnnotation::PositionType::World
        : vtkh::TextAnnotation::PositionType::Screen;
      annotation.m_position[0] = position[0];
      annotation.m_position[1] = position[1];
      annotation.m_position[2] = position.size() == 3 ? position[2] : 0.f;
    }

    if(annotation_node.has_path("scale"))
    {
      annotation.m_scale = parse_annotation_float(annotation_node["scale"]);
    }

    if(annotation_node.has_path("angle"))
    {
      annotation.m_angle = parse_annotation_float(annotation_node["angle"]);
    }

    if(annotation_node.has_path("horizontal_alignment"))
    {
      annotation.m_horizontal_alignment =
        parse_horizontal_text_alignment(annotation_node["horizontal_alignment"]);
    }

    if(annotation_node.has_path("vertical_alignment"))
    {
      annotation.m_vertical_alignment =
        parse_vertical_text_alignment(annotation_node["vertical_alignment"]);
    }

    if(annotation_node.has_path("color"))
    {
      const conduit::Node &color_node = annotation_node["color"];
      const std::vector<float> color = parse_annotation_float_array(color_node);
      annotation.m_color.Components[0] = color[0];
      annotation.m_color.Components[1] = color[1];
      annotation.m_color.Components[2] = color[2];
      annotation.m_color.Components[3] =
        color.size() == 4 ? color[3] : 1.f;
      annotation.m_use_color = true;
    }

    text_annotations.push_back(annotation);
  }

  return text_annotations;
}

//-----------------------------------------------------------------------------

vtkh::TextAnnotation
create_time_annotation(const conduit::Node &metadata,
                       const viskores::Vec2f_32 position =
                         viskores::Vec2f_32(-0.95f, -0.92f),
                       const bool use_color = false,
                       const viskores::rendering::Color color =
                         viskores::rendering::Color(1.f, 1.f, 1.f, 1.f))
{
  vtkh::TextAnnotation annotation;
  annotation.m_position = viskores::Vec3f_32(position[0], position[1], 0.f);
  annotation.m_vertical_alignment = -1.f;
  annotation.m_use_color = use_color;
  annotation.m_color = color;

  std::string time_txt = "";
  if(metadata.has_path("time"))
  {
    time_txt = conduit_fmt::format("time: {}",metadata["time"].to_float64());
  }

  std::string cycle_txt = "";
  if(metadata.has_path("cycle"))
  {
    cycle_txt = conduit_fmt::format("cycle: {}", metadata["cycle"].to_int64());
  }

  annotation.m_text = time_txt + (time_txt.empty() ? "" : " ") + cycle_txt;
  return annotation;
}

//-----------------------------------------------------------------------------

void
parse_time_annotation(const conduit::Node &time_annotation_node,
                      const conduit::Node &metadata,
                      vtkh::Render &render)
{
  if(!metadata.has_path("time") && !metadata.has_path("cycle"))
  {
    return;
  }

  if(time_annotation_node.dtype().is_string() &&
     time_annotation_node.as_string() == "false")
  {
    return;
  }

  viskores::Vec2f_32 position(-0.95f, -0.92f);
  viskores::rendering::Color color(1.f, 1.f, 1.f, 1.f);
  bool use_color = false;

  if(time_annotation_node.dtype().is_object() &&
     time_annotation_node.has_path("position"))
  {
    const std::vector<float> position_values =
      parse_annotation_float_array(time_annotation_node["position"]);
    position[0] = position_values[0];
    position[1] = position_values[1];
  }

  if(time_annotation_node.dtype().is_object() &&
     time_annotation_node.has_path("color"))
  {
    const std::vector<float> color_values =
      parse_annotation_float_array(time_annotation_node["color"]);
    color.Components[0] = color_values[0];
    color.Components[1] = color_values[1];
    color.Components[2] = color_values[2];
    color.Components[3] = color_values.size() == 4 ? color_values[3] : 1.f;
    use_color = true;
  }

  if(time_annotation_node.dtype().is_object() &&
     time_annotation_node.has_path("end_time") &&
     metadata.has_path("time"))
  {
    const double start_time = time_annotation_node.has_path("start_time")
      ? time_annotation_node["start_time"].to_float64()
      : 0.;
    const double end_time = time_annotation_node["end_time"].to_float64();
    const double time = metadata["time"].to_float64();
    float progress = end_time == start_time
      ? (time >= end_time ? 1.f : 0.f)
      : static_cast<float>((time - start_time) / (end_time - start_time));
    progress = progress < 0.f ? 0.f : progress;
    progress = progress > 1.f ? 1.f : progress;
    render.SetTimeAnnotationProgress(position, progress, use_color, color);
  }

  render.AddTextAnnotation(create_time_annotation(metadata,
                                                  position,
                                                  use_color,
                                                  color));
}

//-----------------------------------------------------------------------------

vtkh::Render parse_render(const conduit::Node &render_node,
                          viskores::Bounds &bounds,
                          const std::string &image_name)
{
  int image_width;
  int image_height;

  parse_image_dims(render_node, image_width, image_height);

  //
  // for now, all the canvases we support are the same
  // so passing MakeRender a RayTracer is ok
  //
  vtkh::Render render = vtkh::MakeRender(image_width,
                                         image_height,
                                         bounds,
                                         image_name);
  Node meta = Metadata::n_metadata;
  if(meta.has_path("comments"))
  {
    const conduit::Node comments_node = meta["comments"];
    const int num_comments = comments_node.number_of_children();
    std::vector<std::string> comments;
    for(int i = 0; i < num_comments; ++i)
    {
      comments.push_back(comments_node.child(i).to_yaml());
    }
    render.SetComments(comments);
  }

  //
  // render create a default camera. Now get it and check for
  // values that override the default view
  //
  if(render_node.has_path("camera"))
  {
    viskores::rendering::Camera camera = render.GetCamera();
    parse_camera(render_node["camera"], camera);
    render.SetCamera(camera);
  }
  if(render_node.has_path("shading"))
  {
    bool on = render_node["shading"].as_string() == "enabled";
    render.SetShadingOn(on);
  }

  bool annot_all_off = false;
  if(render_node.has_path("annotations"))
  {
    if(!render_node["annotations"].dtype().is_string())
    {
      ASCENT_ERROR("render/annotations node must be a string value");
    }
    const std::string annot = render_node["annotations"].as_string();
    // default is always render annotations
    if(annot == "false")
    {
      render.DoRenderAnnotations(false);
      annot_all_off = true;
    }
  }

  if(!annot_all_off && render_node.has_path("world_annotations"))
  {
    if(!render_node["world_annotations"].dtype().is_string())
    {
      ASCENT_ERROR("render/world_annotations node must be a string value");
    }
    const std::string annot = render_node["world_annotations"].as_string();
    // default is always render world annotations
    if(annot == "false")
    {
      render.DoRenderWorldAnnotations(false);
    }
  }

  if(!annot_all_off && render_node.has_path("screen_annotations"))
  {
    if(!render_node["screen_annotations"].dtype().is_string())
    {
      ASCENT_ERROR("render/screen_annotations node must be a string value");
    }
    const std::string annot = render_node["screen_annotations"].as_string();
    // default is always render screen annotations
    if(annot == "false")
    {
      render.DoRenderScreenAnnotations(false);
    }
  }

  if(!annot_all_off && render_node.has_path("text_annotations"))
  {
    const conduit::Node &text_annotations_node = render_node["text_annotations"];
    if(text_annotations_node.dtype().is_string())
    {
      render.DoRenderTextAnnotations(false);
    }
    else
    {
      render.SetTextAnnotations(parse_text_annotations(text_annotations_node));
    }
  }

  if(!annot_all_off && render_node.has_path("time_annotation"))
  {
    parse_time_annotation(render_node["time_annotation"], meta, render);
  }

  if(render_node.has_path("render_bg"))
  {
    if(!render_node["render_bg"].dtype().is_string())
    {
      ASCENT_ERROR("render/render_bg node must be a string value");
    }
    const std::string render_bg = render_node["render_bg"].as_string();
    // default is always render the background
    // off will make the background transparent
    if(render_bg == "false")
    {
      render.DoRenderBackground(false);
    }
  }

  if(render_node.has_path("bg_color"))
  {
    if(!render_node["bg_color"].dtype().is_number() ||
       render_node["bg_color"].dtype().number_of_elements() != 3)
    {
      ASCENT_ERROR("render/bg_color node must be an array of 3 values");
    }
    conduit::Node n;
    render_node["bg_color"].to_float32_array(n);
    const float32 *color = n.as_float32_ptr();
    float32 color4f[4];
    color4f[0] = color[0];
    color4f[1] = color[1];
    color4f[2] = color[2];
    color4f[3] = 1.f;
    render.SetBackgroundColor(color4f);
  }

  if(render_node.has_path("fg_color"))
  {
    if(!render_node["fg_color"].dtype().is_number() ||
       render_node["fg_color"].dtype().number_of_elements() != 3)
    {
      ASCENT_ERROR("render/fg_color node must be an array of 3 values");
    }
    conduit::Node n;
    render_node["fg_color"].to_float32_array(n);
    const float32 *color = n.as_float32_ptr();
    float32 color4f[4];
    color4f[0] = color[0];
    color4f[1] = color[1];
    color4f[2] = color[2];
    color4f[3] = 1.f;
    render.SetForegroundColor(color4f);
  }

  float axis_scale_x = 1.f;
  float axis_scale_y = 1.f;
  float axis_scale_z = 1.f;

  if(render_node.has_path("axis_scale_x"))
  {
    axis_scale_x = render_node["axis_scale_x"].to_float32();
  }

  if(render_node.has_path("axis_scale_y"))
  {
    axis_scale_y = render_node["axis_scale_y"].to_float32();
  }

  if(render_node.has_path("axis_scale_z"))
  {
    axis_scale_z = render_node["axis_scale_z"].to_float32();
  }

  render.ScaleWorldAnnotations(axis_scale_x, axis_scale_y, axis_scale_z);

  if(render_node.has_path("color_bar_position"))
  {
    if(!render_node["color_bar_position"].dtype().is_number() ||
		    render_node["color_bar_position"].dtype().number_of_elements()%4 != 0)
    {
      ASCENT_ERROR("render/color_bar_position must be an array of 4 values for each color bar");
    }

    int positions = render_node["color_bar_position"].dtype().number_of_elements()/4;
    std::vector<viskores::Bounds> cb_position;
    for(int i = 0; i < positions; i++)
    {
      conduit::Node n;
      render_node["color_bar_position"].to_float32_array(n);
      const float32 *cb_pos = n.as_float32_ptr();
      viskores::Bounds pos(viskores::Range(cb_pos[0+4*i],cb_pos[1+4*i]),
			viskores::Range(cb_pos[2+4*i],cb_pos[3+4*i]),
			viskores::Range(0.0,0.0));
      cb_position.push_back(pos);
    }
    render.SetColorBarPosition(cb_position);

  }

  if(render_node.has_path("tiled_rendering"))
  {
    if(!render_node["tiled_rendering"].dtype().is_string())
    {
      ASCENT_ERROR("render/tiled_rendering node must be a string value");
    }
    const std::string tiled_rendering = render_node["tiled_rendering"].as_string();

    // https://github.com/Alpine-DAV/ascent/issues/1754
    // current default is tiled rendering is OFF

    // plumb both settings, so logic will be same regardless of default
    if(tiled_rendering == "true")
    {
      render.SetTiledRendering(true);
    }
    else if(tiled_rendering == "false")
    {
      render.SetTiledRendering(false);
    }
  }

  if(render_node.has_path("tiled_rendering_type"))
  {
    if(!render_node["tiled_rendering_type"].dtype().is_string())
    {
      ASCENT_ERROR("render/tiled_rendering_type node must be a string value");
    }
    const std::string tiled_rendering_type = render_node["tiled_rendering_type"].as_string();
    if(tiled_rendering_type == "square_tiles")
    {
      render.SetTiledRenderingType(vtkh::Render::TiledRenderingType::SquareTiles);
    }
    else if(tiled_rendering_type == "rectangular_tiles")
    {
      render.SetTiledRenderingType(vtkh::Render::TiledRenderingType::RectangularTiles);
    }
    else if(tiled_rendering_type == "horizontal_strips")
    {
      render.SetTiledRenderingType(vtkh::Render::TiledRenderingType::HorizontalStrips);
    }
    else if(tiled_rendering_type == "vertical_strips")
    {
      render.SetTiledRenderingType(vtkh::Render::TiledRenderingType::VerticalStrips);
    }
    else if(tiled_rendering_type == "optimized_tiles")
    {
      render.SetTiledRenderingType(vtkh::Render::TiledRenderingType::OptimizedTiles);
    }
    else
    {
      ASCENT_ERROR("invalid type for render/tiled_rendering_type");
    }
  }

  if(render_node.has_path("tile_width"))
  {
    render.SetTileWidth(render_node["tile_width"].to_int32());
  }

  if(render_node.has_path("tile_height"))
  {
    render.SetTileHeight(render_node["tile_height"].to_int32());
  }

  return render;
}

class CinemaManager
{
protected:
  std::vector<viskores::rendering::Camera> m_cameras;
  std::vector<std::string>             m_image_names;
  std::vector<std::tuple<float,float>> m_camera_angles;
  std::vector<float>                   m_phi_values;
  std::vector<float>                   m_theta_values;
  std::vector<float>                   m_times;
  std::string                          m_csv;

  viskores::Bounds                         m_bounds;
  int                                  m_phi;
  float                                m_phi_min;
  float                                m_phi_inc;
  int                                  m_theta;
  float                                m_theta_min;
  float                                m_theta_inc;
  std::string                          m_image_name;
  std::string                          m_image_path;
  std::string                          m_db_path;
  std::string                          m_base_path;
  float                                m_time;
public:
  CinemaManager(viskores::Bounds bounds,
                const conduit::Node &render_node,
                const std::string image_name,
                const std::string path)
    : m_bounds(bounds),
      m_image_name(image_name),
      m_time(0.f)
  {
    if(render_node.has_path("phi_theta_positions"))
    {
      const conduit::Node &positions = render_node["phi_theta_positions"];
      for (int p = 0; p < positions.number_of_children(); ++p)
      {
        float64_accessor phi_theta = positions[p].as_float64_accessor();
        if (phi_theta.number_of_elements() != 2)
        {
          ASCENT_ERROR("Cinema camera phi_theta_positions must be an array of tuples");
        }
        std::tuple<float,float> angles(phi_theta[0], phi_theta[1]);
        m_camera_angles.push_back(angles);
      }
    }
    else
    {
      // Handle phi.
      if(render_node.has_path("phi"))
      {
        m_phi_min = -180.0;
        m_phi = render_node["phi"].to_int32();
        m_phi_inc = 360.0 / double(m_phi);
        this->create_angles_from_range(m_phi_values, m_phi_min, m_phi_inc, m_phi);
      }
      else if(render_node.has_path("phi_angles"))
      {
        float64_accessor phi_angles = render_node["phi_angles"].as_float64_accessor();
        for(int p = 0; p < phi_angles.number_of_elements(); ++p)
        {
          m_phi_values.push_back(phi_angles[p]);
        }
      }
      else if(render_node.has_path("phi_range") && render_node.has_path("dphi"))
      {
        float64_accessor phi_range = render_node["phi_range"].as_float64_accessor();
        if (phi_range[0] >= phi_range[1])
        {
          ASCENT_ERROR("Cinema camera phi_range[0] must be less that phi_range[1]");
        }
        m_phi_min = phi_range[0];
        m_phi_inc = render_node["dphi"].to_float64();
        m_phi =  int(floor((phi_range[1] - phi_range[0] + 1.0e-6) / m_phi_inc)) + 1;
        this->create_angles_from_range(m_phi_values, m_phi_min, m_phi_inc, m_phi);
      }
      else if(render_node.has_path("phi_range") && render_node.has_path("phi_num_angles"))
      {
        float64_accessor phi_range = render_node["phi_range"].as_float64_accessor();
        if (phi_range[0] >= phi_range[1])
        {
          ASCENT_ERROR("Cinema camera phi_range[0] must be less that phi_range[1]");
        }
        m_phi_min = phi_range[0];
        m_phi = render_node["phi_num_angles"].to_int32();
        m_phi_inc =  (phi_range[1] - phi_range[0]) / double(m_phi - 1);
        this->create_angles_from_range(m_phi_values, m_phi_min, m_phi_inc, m_phi);
      }
      else
      {
        ASCENT_ERROR("Cinema camera must specify phi or phi_range");
      }

      // Handle theta.
      if(render_node.has_path("theta"))
      {
        m_theta_min = 0.0;
        m_theta = render_node["theta"].to_int32();
        m_theta_inc = 180.0 / double(m_theta);
        this->create_angles_from_range(m_theta_values, m_theta_min, m_theta_inc, m_theta);
      }
      else if(render_node.has_path("theta_angles"))
      {
        float64_accessor theta_angles = render_node["theta_angles"].as_float64_accessor();
        for(int t = 0; t < theta_angles.number_of_elements(); ++t)
        {
          m_theta_values.push_back(theta_angles[t]);
        }
      }
      else if(render_node.has_path("theta_range") && render_node.has_path("dtheta"))
      {
        float64_accessor theta_range = render_node["theta_range"].as_float64_accessor();
        if (theta_range[0] >= theta_range[1])
        {
          ASCENT_ERROR("Cinema camera theta_range[0] must be less that theta_range[1]");
        }
        m_theta_min = theta_range[0];
        m_theta_inc = render_node["dtheta"].to_float64();
        m_theta =  int(floor((theta_range[1] - theta_range[0] + 1.0e-6) / m_theta_inc)) + 1;
        this->create_angles_from_range(m_theta_values, m_theta_min, m_theta_inc, m_theta);
      }
      else if(render_node.has_path("theta_range") && render_node.has_path("theta_num_angles"))
      {
        float64_accessor theta_range = render_node["theta_range"].as_float64_accessor();
        if (theta_range[0] >= theta_range[1])
        {
          ASCENT_ERROR("Cinema camera theta_range[0] must be less that theta_range[1]");
        }
        m_theta_min = theta_range[0];
        m_theta = render_node["theta_num_angles"].to_int32();
        m_theta_inc =  (theta_range[1] - theta_range[0]) / double(m_theta - 1);
        this->create_angles_from_range(m_theta_values, m_theta_min, m_theta_inc, m_theta);
      }
      else
      {
        ASCENT_ERROR("Cinema camera must specify theta or theta_range");
      }

      this->create_cinema_angles();
    }

    this->create_cinema_cameras(bounds);
    m_csv = "phi,theta,time,FILE\n";

    m_base_path = conduit::utils::join_file_path(path, "cinema_databases");
  }

  CinemaManager()
  {
    ASCENT_ERROR("Cannot create un-initialized CinemaManger");
  }

  std::string db_path()
  {
       return conduit::utils::join_file_path(m_base_path, m_image_name);
  }

  void set_bounds(viskores::Bounds &bounds)
  {
    if(bounds != m_bounds)
    {
      this->create_cinema_cameras(bounds);
    }
  }

  void add_time_step()
  {
    m_times.push_back(m_time);

    int rank = 0;
#ifdef ASCENT_MPI_ENABLED
    MPI_Comm mpi_comm = MPI_Comm_f2c(Workspace::default_mpi_comm());
    MPI_Comm_rank(mpi_comm, &rank);
#endif
    if(rank == 0 && !conduit::utils::is_directory(m_base_path))
    {
        conduit::utils::create_directory(m_base_path);
    }

    // add a database path
    m_db_path = db_path();

    // note: there is an implicit assumption here that these
    // resources are static and only need to be generated one
    if(rank == 0 && !conduit::utils::is_directory(m_db_path))
    {
        conduit::utils::create_directory(m_db_path);

        // load cinema web resources from compiled in resource tree
        Node cinema_rc;
        ascent::resources::load_compiled_resource_tree("cinema_web",
                                                        cinema_rc);
        if(cinema_rc.dtype().is_empty())
        {
            ASCENT_ERROR("Failed to load compiled resources for cinema_web");
        }

        ascent::resources::expand_resource_tree_to_file_system(cinema_rc,
                                                               m_db_path);
    }

    std::stringstream ss;
    ss<<fixed<<showpoint;
    ss<<std::setprecision(1)<<m_time;
    // add a time step path
    m_image_path = conduit::utils::join_file_path(m_db_path,ss.str());

    if(!conduit::utils::is_directory(m_image_path))
    {
        conduit::utils::create_directory(m_image_path);
    }

    m_time += 1.f;
  }

  void fill_renders(std::vector<vtkh::Render> *renders,
                    const conduit::Node &render_node)
  {
    conduit::Node render_copy = render_node;

    // allow zoom to be adjusted
    conduit::Node zoom;
    if(render_copy.has_path("camera/zoom"))
    {
        float zoom_val = render_node["camera/zoom"].to_value();
        if (zoom_val <= 0) {
            ASCENT_ERROR("Zoom must be greater than zero. Default zoom is 1.\n");
        }

        zoom = render_copy["camera/zoom"];
    }

    // cinema is controlling the camera so get
    // rid of it
    if(render_copy.has_path("camera"))
    {
      render_copy["camera"].reset();
    }

    std::string tmp_name = "";
    vtkh::Render render = detail::parse_render(render_copy,
                                               m_bounds,
                                               tmp_name);
    const int num_renders = m_image_names.size();

    for(int i = 0; i < num_renders; ++i)
    {
      vtkh::Render tmp = render.Copy();
      std::string image_name = conduit::utils::join_file_path(m_image_path , m_image_names[i]);

      tmp.SetImageName(image_name);
      // we have to make a copy of the camera because
      // zoom is additive for some reason
      viskores::rendering::Camera camera = m_cameras[i];

      if(!zoom.dtype().is_empty())
      {
        // Allow default zoom to be overridden
        double viskores_zoom = zoom_to_viskores_zoom(zoom.to_float64());
        camera.Zoom(viskores_zoom);
      }

      tmp.SetCamera(camera);

      renders->push_back(tmp);
    }
  }

  std::string get_string(const float value)
  {
    std::stringstream ss;
    ss<<std::fixed<<std::setprecision(1)<<value;
    return ss.str();
  }

  void write_metadata()
  {
    int rank = 0;
#ifdef ASCENT_MPI_ENABLED
    MPI_Comm mpi_comm = MPI_Comm_f2c(Workspace::default_mpi_comm());
    MPI_Comm_rank(mpi_comm, &rank);
#endif
    if(rank != 0)
    {
      return;
    }
    conduit::Node meta;
    meta["type"] = "simple";
    meta["version"] = "1.1";
    meta["metadata/type"] = "parametric-image-stack";
    meta["name_pattern"] = "{time}/{phi}_{theta}_" + m_image_name + ".png";

    conduit::Node times;
    times["default"] = get_string(m_times[0]);
    times["label"] = "time";
    times["type"] = "range";
    // we have to make sure that this maps to a json array
    const int t_size = m_times.size();
    for(int i = 0; i < t_size; ++i)
    {
      times["values"].append().set(get_string(m_times[i]));
    }

    meta["arguments/time"] = times;

    const int phi_size = m_phi_values.size();
    if (phi_size > 0)
    {
      conduit::Node phis;
      phis["default"] = get_string(m_phi_values[0]);
      phis["label"] = "phi";
      phis["type"] = "range";
      for(int i = 0; i < phi_size; ++i)
      {
        phis["values"].append().set(get_string(m_phi_values[i]));
      }

      meta["arguments/phi"] = phis;
    }

    const int theta_size = m_theta_values.size();
    if (theta_size > 0)
    {
      conduit::Node thetas;
      thetas["default"] = get_string(m_theta_values[0]);
      thetas["label"] = "theta";
      thetas["type"] = "range";
      for(int i = 0; i < theta_size; ++i)
      {
        thetas["values"].append().set(get_string(m_theta_values[i]));
      }

      meta["arguments/theta"] = thetas;
    }

    meta.save(m_db_path + "/info.json","json");

    // also generate info.js, a simple javascript variant of
    // info.json that our index.html reads directly to
    // avoid ajax

    std::ofstream out_js(m_db_path + "/info.js");
    out_js<<"var info =";
    meta.to_json_stream(out_js);
    out_js.close();

    //append current data to our csv file
    std::stringstream csv;

    csv<<m_csv;
    std::string current_time = get_string(m_times[t_size - 1]);
    for(int a = 0; a < m_camera_angles.size(); ++a)
    {
      std::string phi = get_string(std::get<0>(m_camera_angles[a]));
      std::string theta = get_string(std::get<1>(m_camera_angles[a]));
      csv<<phi<<",";
      csv<<theta<<",";
      csv<<current_time<<",";
      csv<<current_time<<"/"<<phi<<"_"<<theta<<"_"<<m_image_name<<".png\n";
    }

    m_csv = csv.str();
    std::ofstream out(m_db_path + "/data.csv");
    out<<m_csv;
    out.close();

  }

private:
  void create_angles_from_range(std::vector<float> &angles, const float min,
                                const float inc, const int n_angles)
  {
    for(int a = 0; a < n_angles; ++a)
    {
      float angle =  float(min + inc * double(a));
      angles.push_back(angle);

    } // angles
  }

  void create_cinema_angles()
  {
    for(int p = 0; p < m_phi_values.size(); ++p)
    {
      for(int t = 0; t < m_theta_values.size(); ++t)
      {
        std::tuple<float,float> angles(m_phi_values[p], m_theta_values[t]);
        m_camera_angles.push_back(angles);

      } // theta
    } // phi
  }

  void create_cinema_cameras(viskores::Bounds bounds)
  {
    m_cameras.clear();
    m_image_names.clear();
    using viskoresVec3f = viskores::Vec<viskores::Float32,3>;
    viskoresVec3f center = bounds.Center();
    viskores::Vec<viskores::Float32,3> totalExtent;
    totalExtent[0] = viskores::Float32(bounds.X.Length());
    totalExtent[1] = viskores::Float32(bounds.Y.Length());
    totalExtent[2] = viskores::Float32(bounds.Z.Length());

    viskores::Float32 radius = viskores::Magnitude(totalExtent) * 2.5 / 2.0;

    for(int a = 0; a < m_camera_angles.size(); ++a)
    {
      viskores::rendering::Camera camera;
      camera.ResetToBounds(bounds);

      //
      //  spherical coords start (r=1, theta = 0, phi = 0)
      //  (x = 0, y = 0, z = 1)
      //

      viskoresVec3f pos(0.f,0.f,1.f);
      viskoresVec3f up(0.f,1.f,0.f);

      viskores::Matrix<viskores::Float32,4,4> phi_rot;
      viskores::Matrix<viskores::Float32,4,4> theta_rot;
      viskores::Matrix<viskores::Float32,4,4> rot;

      const float phi = std::get<0>(m_camera_angles[a]);
      const float theta = std::get<1>(m_camera_angles[a]);

      phi_rot = viskores::Transform3DRotateZ(phi);
      theta_rot = viskores::Transform3DRotateX(theta);
      rot = viskores::MatrixMultiply(phi_rot, theta_rot);

      up = viskores::Transform3DVector(rot, up);
      viskores::Normalize(up);

      pos = viskores::Transform3DPoint(rot, pos);
      pos = pos * radius + center;

      camera.SetViewUp(up);
      camera.SetLookAt(center);
      camera.SetPosition(pos);

      std::stringstream ss;
      ss<<get_string(phi)<<"_"<<get_string(theta)<<"_";

      m_image_names.push_back(ss.str() + m_image_name);
      m_cameras.push_back(camera);

    } // angles
  }

}; // CinemaManager

class CinemaDatabases
{
private:
  static std::map<std::string, CinemaManager> m_databases;
public:

  static bool db_exists(std::string db_name)
  {
    auto it = m_databases.find(db_name);
    return it != m_databases.end();
  }

  static void create_db(viskores::Bounds bounds,
                        const conduit::Node &render_node,
                        std::string db_name,
                        std::string path)
  {
    if(db_exists(db_name))
    {
      ASCENT_ERROR("Creation failed: cinema database already exists");
    }

    m_databases.emplace(std::make_pair(db_name, CinemaManager(bounds, render_node, db_name, path)));
  }

  static CinemaManager& get_db(std::string db_name)
  {
    if(!db_exists(db_name))
    {
      ASCENT_ERROR("Cinema db '"<<db_name<<"' does not exist.");
    }

    return m_databases[db_name];
  }
};

std::map<std::string, CinemaManager> CinemaDatabases::m_databases;

//-----------------------------------------------------------------------------
};
//-----------------------------------------------------------------------------
// -- end namespace detail --
//-----------------------------------------------------------------------------

//-----------------------------------------------------------------------------
CreateRenders::CreateRenders()
:Filter()
{
// empty
}

//-----------------------------------------------------------------------------
CreateRenders::~CreateRenders()
{
// empty
}

//-----------------------------------------------------------------------------
void
CreateRenders::declare_interface(Node &i)
{
    i["type_name"] = "create_renders";
    i["port_names"].append() = "scene";
    i["port_names"].append() = "bounds";
    i["output_port"] = "true";

    // ----------- Define Param Schema -----------
    conduit::Node &param_schema = i["param_schema"];
    param_schema["type"] = "object";
    param_schema["additionalProperties"] = false;

    string_schema(param_schema["properties/image_name"]);
    string_schema(param_schema["properties/image_prefix"]);

    // --- render ---
    conduit::Node render_schema;
    render_schema["type"] = "object";
    render_schema["additionalProperties"] = false;
    string_schema(render_schema["properties/image_name"]);
    string_schema(render_schema["properties/image_prefix"]);
    integer_schema(render_schema["properties/image_width"], true, 0, std::numeric_limits<int>::max(), 0);
    integer_schema(render_schema["properties/image_height"], true, 0, std::numeric_limits<int>::max(), 0);
    ignore_schema(render_schema["properties/scene_bounds"]);
    ignore_schema(render_schema["properties/type"]);
    ignore_schema(render_schema["properties/phi"]);
    ignore_schema(render_schema["properties/phi_range"]);
    ignore_schema(render_schema["properties/dphi"]);
    ignore_schema(render_schema["properties/phi_num_angles"]);
    ignore_schema(render_schema["properties/phi_angles"]);
    ignore_schema(render_schema["properties/theta"]);
    ignore_schema(render_schema["properties/theta_range"]);
    ignore_schema(render_schema["properties/dtheta"]);
    ignore_schema(render_schema["properties/theta_num_angles"]);
    ignore_schema(render_schema["properties/theta_angles"]);
    ignore_schema(render_schema["properties/phi_theta_positions"]);
    ignore_schema(render_schema["properties/db_name"]);
    ignore_schema(render_schema["properties/output_path"]);
    ignore_schema(render_schema["properties/render_bg"]);
    string_schema(render_schema["properties/annotations"]);
    string_schema(render_schema["properties/world_annotations"]);
    string_schema(render_schema["properties/screen_annotations"]);
    detail::text_annotations_schema(render_schema["properties/text_annotations"]);
    detail::time_annotation_schema(render_schema["properties/time_annotation"]);
    ignore_schema(render_schema["properties/axis_scale_x"]);
    ignore_schema(render_schema["properties/axis_scale_y"]);
    ignore_schema(render_schema["properties/axis_scale_z"]);
    ignore_schema(render_schema["properties/fg_color"]);
    ignore_schema(render_schema["properties/bg_color"]);
    ignore_schema(render_schema["properties/shading"]);
    ignore_schema(render_schema["properties/use_original_bounds"]);
    ignore_schema(render_schema["properties/dataset_bounds"]);
    ignore_schema(render_schema["properties/color_bar_position"]);
    ignore_schema(render_schema["properties/tiled_rendering"]);
    ignore_schema(render_schema["properties/tiled_rendering_type"]);
    ignore_schema(render_schema["properties/tile_width"]);
    ignore_schema(render_schema["properties/tile_height"]);

    conduit::Node &auto_camera_schema = render_schema["properties/auto_camera"];
    auto_camera_schema["type"] = "object";
    auto_camera_schema["additionalProperties"] = false;
    ignore_schema(auto_camera_schema["properties/metric"]);
    ignore_schema(auto_camera_schema["properties/field"]);
    ignore_schema(auto_camera_schema["properties/samples"]);
    ignore_schema(auto_camera_schema["properties/bins"]);
    ignore_schema(auto_camera_schema["properties/height"]);
    ignore_schema(auto_camera_schema["properties/width"]);

    // --- Camera ---
    conduit::Node &camera_schema = render_schema["properties/camera"];
    camera_schema["type"] = "object";

    conduit::Node &ascent_camera_schema = camera_schema["oneOf"].append();
    ascent_camera_schema["type"] = "object";
    ascent_camera_schema["additionalProperties"] = false;
    ignore_schema(ascent_camera_schema["properties/2d"]);
    ignore_schema(ascent_camera_schema["properties/look_at"]);
    ignore_schema(ascent_camera_schema["properties/position"]);
    ignore_schema(ascent_camera_schema["properties/up"]);
    ignore_schema(ascent_camera_schema["properties/fov"]);
    ignore_schema(ascent_camera_schema["properties/xpan"]);
    ignore_schema(ascent_camera_schema["properties/ypan"]);
    ignore_schema(ascent_camera_schema["properties/zoom"]);
    ignore_schema(ascent_camera_schema["properties/near_plane"]);
    ignore_schema(ascent_camera_schema["properties/far_plane"]);
    ignore_schema(ascent_camera_schema["properties/azimuth"]);
    ignore_schema(ascent_camera_schema["properties/elevation"]);

    conduit::Node &visit_camera_schema = camera_schema["oneOf"].append();
    visit_camera_schema["type"] = "object";
    visit_camera_schema["additionalProperties"] = false;
    ignore_schema(visit_camera_schema["properties/windowCoords"]);
    ignore_schema(visit_camera_schema["properties/view_normal"]);
    ignore_schema(visit_camera_schema["properties/focus"]);
    ignore_schema(visit_camera_schema["properties/view_up"]);
    ignore_schema(visit_camera_schema["properties/view_angle"]);
    ignore_schema(visit_camera_schema["properties/parallel_scale"]);
    ignore_schema(visit_camera_schema["properties/near_plane"]);
    ignore_schema(visit_camera_schema["properties/far_plane"]);
    ignore_schema(visit_camera_schema["properties/image_pan"]);
    ignore_schema(visit_camera_schema["properties/image_zoom"]);
    ignore_schema(visit_camera_schema["properties/perspective"]);
    ignore_schema(visit_camera_schema["properties/eye_angle"]);
    ignore_schema(visit_camera_schema["properties/center_of_rotation_set"]);
    ignore_schema(visit_camera_schema["properties/center_of_rotation"]);
    ignore_schema(visit_camera_schema["properties/axis_3d_scale_flag"]);
    ignore_schema(visit_camera_schema["properties/axis_3d_scale"]);
    ignore_schema(visit_camera_schema["properties/shear"]);
    ignore_schema(visit_camera_schema["properties/window_valid"]);

    array_schema(param_schema["properties/renders"], render_schema);
}

//-----------------------------------------------------------------------------

void
CreateRenders::execute()
{

    if(!input(0).check_type<detail::AscentScene>())
    {
        ASCENT_ERROR("'scene' must be a AscentScene * instance");
    }

    if(!input(1).check_type<conduit::Node>())
    {
      ASCENT_ERROR("'bounds' input must be a conduit::Node * instance");
    }
    

    int mpi_comm_id = -1;
    int rank = 0;
#ifdef ASCENT_MPI_ENABLED
    mpi_comm_id = Workspace::default_mpi_comm();
    MPI_Comm mpi_comm = MPI_Comm_f2c(mpi_comm_id);
    MPI_Comm_rank(mpi_comm, &rank);
#endif

    detail::AscentScene *scene = input<detail::AscentScene>(0);
    conduit::Node *n_bounds = input<conduit::Node>(1);

    // if you want to see all of the bounds info
    // std::cout << n_bounds->to_yaml() << std::endl;

    viskores::Bounds bounds;

    //// if we want view based on all topologies
    //// note: this can be different than the original bounds, it includes
    //// all topologies after pipelines (if any)

    // if(n_bounds->has_child("__all_topologies__"))
    // {
    //     detail::conduit_node_to_viskores_bounds(n_bounds->fetch("__all_topologies__"),bounds);
    // }

    // get bounds for active topologies
    const std::vector<std::string> active_topos = scene->active_topologies();
    for(auto topo : active_topos)
    {
        if(n_bounds->has_child(topo))
        {
           viskores::Bounds topo_bounds;
           detail::conduit_node_to_viskores_bounds(n_bounds->fetch(topo),topo_bounds);
           bounds.Include(topo_bounds);
        }
    }

    std::vector<vtkh::Render> *renders = new std::vector<vtkh::Render>();

    // figure out if we need the original bounds for the scene
    bool needs_original_bounds = false;
    if(params().has_path("renders"))
    {
      const conduit::Node renders_node = params()["renders"];
      const int num_renders = renders_node.number_of_children();

      for(int i = 0; i < num_renders; ++i)
      {
        const conduit::Node &render_node = renders_node.child(i);
        if(render_node.has_path("use_original_bounds"))
        {
          if(render_node["use_original_bounds"].as_string() == "true")
          {
            needs_original_bounds = true;
            break;
          }
        }
      }
    }
    else
    {
      if(params().has_path("use_original_bounds"))
      {
        if(params()["use_original_bounds"].as_string() == "true")
        {
          needs_original_bounds = true;
        }
      }
    }

    viskores::Bounds original_bounds;
    if(needs_original_bounds)
    {
      DataObject *source
        = graph().workspace().registry().fetch<DataObject>("source_object");
      original_bounds = source->as_vtkh_collection()->global_bounds();
    }


    if(params().has_path("renders"))
    {
      const conduit::Node &renders_node = params()["renders"];
      const int num_renders = renders_node.number_of_children();

      for(int i = 0; i < num_renders; ++i)
      {
        const conduit::Node &render_node = renders_node.child(i);
        viskores::Bounds scene_bounds(bounds);
        if(render_node.has_path("use_original_bounds"))
        {
          if(render_node["use_original_bounds"].as_string() == "true")
          {
            scene_bounds = original_bounds;
          }
        }

        std::string image_name;

        bool is_cinema = false;
        bool is_auto_camera = false;

        if(render_node.has_path("type"))
        {
          if(render_node["type"].as_string() == "cinema")
          {
            is_cinema = true;
          }
          if(render_node["type"].as_string() == "auto_camera")
          {
            is_auto_camera = true;
          }
        }

        if(is_cinema)
        {
          if(!render_node.has_path("db_name"))
          {
            ASCENT_ERROR("Cinema must specify a 'db_name'");
          }

          std::string output_path = default_dir();

          if(render_node.has_path("output_path"))
          {
            output_path = render_node["output_path"].as_string();

            // create a folder if it doesn't exist
            if(rank == 0 && !conduit::utils::is_directory(output_path))
            {
              conduit::utils::create_directory(output_path);
            }
	        }

          if(!render_node.has_path("db_name"))
          {
            ASCENT_ERROR("Cinema must specify a 'db_name'");
          }
          std::string db_name = render_node["db_name"].as_string();
          bool exists = detail::CinemaDatabases::db_exists(db_name);
          if(!exists)
          {
            detail::CinemaDatabases::create_db(bounds,render_node, db_name, output_path);
          }

          detail::CinemaManager &manager = detail::CinemaDatabases::get_db(db_name);
          // add this to the extract results in the registry
          if(!graph().workspace().registry().has_entry("extract_list"))
          {
            conduit::Node *extract_list = new conduit::Node();
            graph().workspace().registry().add<Node>("extract_list",
                                               extract_list,
                                               -1); // cleaned up by ascent main runtime
          }

          conduit::Node *extract_list = graph().workspace().registry().fetch<Node>("extract_list");
          Node &einfo = extract_list->append();
          einfo["type"] = "cinema";
          einfo["path"] = manager.db_path();

          int image_width;
          int image_height;
          parse_image_dims(render_node, image_width, image_height);

          manager.set_bounds(scene_bounds);
          manager.add_time_step();
          manager.fill_renders(renders, render_node);
          manager.write_metadata();
        }
        else
        {
          // this render has a unique name
          if(render_node.has_path("image_name"))
          {
            image_name = render_node["image_name"].as_string();
            image_name = output_dir(image_name);

            conduit::Node err_msg;
            if(!check_dir_path_exists(image_name, mpi_comm_id, err_msg))
            {
              ASCENT_ERROR(err_msg.as_string());
            }
          }
          else if(render_node.has_path("image_prefix"))
          {
            std::stringstream ss;
            ss<<expand_path_special_variables(render_node["image_prefix"].as_string(), ".png", mpi_comm_id);
            image_name = ss.str();
            image_name = output_dir(image_name);

            conduit::Node err_msg;
            if(!check_dir_path_exists(image_name, mpi_comm_id, err_msg))
            {
              ASCENT_ERROR(err_msg.as_string());
            }
          }
          else
          {
            std::string render_name = renders_node.child_names()[i];
            std::string fpath = filter_to_path(this->name());
            ASCENT_ERROR("Render ("<<fpath<<"/"<<render_name<<")"<<
                         " must have either a 'image_name' or "
                         "'image_prefix' parameter");
          }

          if(render_node.has_path("dataset_bounds"))
          {
            float64_accessor d_bounds = render_node["dataset_bounds"].value();
            int num_bounds = d_bounds.number_of_elements();
            
            if(num_bounds != 6)
                  {
                    std::string render_name = renders_node.child_names()[i];
                    std::string fpath = filter_to_path(this->name());
                    ASCENT_ERROR("Render ("<<fpath<<"/"<<render_name<<")"<<
                                 " only provided " << num_bounds << 
                                 " dataset_bounds when 6 are required:" <<
                                 " [xMin,xMax,yMin,yMax,zMin,zMax]");
            }
            if(scene_bounds.X.Min > d_bounds[0])
              scene_bounds.X.Min = d_bounds[0];
            if(scene_bounds.X.Max < d_bounds[1])
              scene_bounds.X.Max = d_bounds[1];
            if(scene_bounds.Y.Min > d_bounds[2])
              scene_bounds.Y.Min = d_bounds[2];
            if(scene_bounds.Y.Max < d_bounds[3])
              scene_bounds.Y.Max = d_bounds[3];
            if(scene_bounds.Z.Min > d_bounds[4])
              scene_bounds.Z.Min = d_bounds[4];
            if(scene_bounds.Z.Max < d_bounds[5])
              scene_bounds.Z.Max = d_bounds[5];
          }
      
          if(is_auto_camera)
          { 
            DataObject *source
              = graph().workspace().registry().fetch<DataObject>("source_object");

            std::shared_ptr<VTKHCollection> collection = source->as_vtkh_collection();
            
            if(!render_node.has_path("auto_camera/field"))
                    ASCENT_ERROR("Auto Camera must specify a 'field'");
            if(!render_node.has_path("auto_camera/metric"))
                    ASCENT_ERROR("Auto Camera must specify a 'metric'");
            if(!render_node.has_path("auto_camera/samples"))
                    ASCENT_ERROR("Auto Camera must specify number of 'samples'");

            std::string field_name = render_node["auto_camera/field"].as_string();
            std::string metric     = render_node["auto_camera/metric"].as_string();
            int samples            = render_node["auto_camera/samples"].to_value();

            if(!collection->has_field(field_name))
            {
              ASCENT_ERROR("Unknown field '"<<field_name<<"' in Auto Camera");
            }

            std::string topo_name = collection->field_topology(field_name);
            vtkh::DataSet &dataset = collection->dataset_by_topology(topo_name);

            vtkh::AutoCamera auto_cam;
            
            int height = 1024;
            int width  = 1024;
            if(render_node.has_path("auto_camera/bins"))
            {
              int bins = render_node["auto_camera/bins"].to_value();
              auto_cam.SetNumBins(bins);
            }
            if(render_node.has_path("auto_camera/height"))
            {
              height = render_node["auto_camera/height"].to_value();
              auto_cam.SetHeight(height);
            }
            if(render_node.has_path("auto_camera/width"))
            {
              width = render_node["auto_camera/width"].to_value();
              auto_cam.SetWidth(width);
            }

            auto_cam.SetInput(&dataset);
            auto_cam.SetField(field_name);
            auto_cam.SetMetric(metric);
            auto_cam.SetNumSamples(samples);
            auto_cam.Update();
                  
            viskores::rendering::Camera *camera = new viskores::rendering::Camera;
            *camera = auto_cam.GetCamera();
            vtkh::Render render = vtkh::MakeRender(width,
                                      height,
                                      scene_bounds,
                                      *camera,
                                      image_name);
            renders->push_back(render);
            delete camera;

          }
          else
          {
            vtkh::Render render = detail::parse_render(render_node,
                                                       scene_bounds,
                                                       image_name);
            renders->push_back(render);
          }
        }
      }
    }
    else
    {
      // This is the path for the default render attached directly to a scene
      std::string image_name;
      if(params().has_path("image_name"))
      {
        image_name =  params()["image_name"].as_string();
      }
      else
      {
        image_name =  params()["image_prefix"].as_string();
        image_name = expand_path_special_variables(image_name, ".png", mpi_comm_id);
        image_name = output_dir(image_name);

        conduit::Node err_msg;
        if(!check_dir_path_exists(image_name, mpi_comm_id, err_msg))
        {
          ASCENT_ERROR(err_msg.as_string());
        }
      }

      viskores::Bounds scene_bounds(bounds);
      if(params().has_path("use_original_bounds"))
      {
        if(params()["use_original_bounds"].as_string() == "true")
        {
          scene_bounds = original_bounds;
        }
      }

      vtkh::Render render = vtkh::MakeRender(1024,
                            1024,
                            scene_bounds,
                            image_name);

      Node meta = Metadata::n_metadata;
      if(meta.has_path("comments"))
      {
        const conduit::Node comments_node = meta["comments"];
        const int num_comments = comments_node.number_of_children();
        std::vector<std::string> comments;
        for(int i = 0; i < num_comments; ++i)
        {
          comments.push_back(comments_node.child(i).to_yaml());
        }
        render.SetComments(comments);
      }

      renders->push_back(render);
    }
    set_output<std::vector<vtkh::Render>>(renders);
}

//-----------------------------------------------------------------------------
VTKHBounds::VTKHBounds()
:Filter()
{
// empty
}

//-----------------------------------------------------------------------------
VTKHBounds::~VTKHBounds()
{
// empty
}

//-----------------------------------------------------------------------------
void
VTKHBounds::declare_interface(Node &i)
{
    i["type_name"] = "vtkh_bounds";
    i["port_names"].append() = "in";
    i["output_port"] = "true";
}


//-----------------------------------------------------------------------------
void
VTKHBounds::execute()
{
    conduit::Node *n_bounds = new conduit::Node();

    if(!input(0).check_type<DataObject>())
    {
        ASCENT_ERROR("VTKHBounds input must be a data object");
    }

    DataObject *data_object = input<DataObject>(0);

    // data could be the result of a failed pipeline
    if(data_object->is_valid())
    {
      std::shared_ptr<VTKHCollection> collection = data_object->as_vtkh_collection();

      viskores::Bounds global_bounds;
      global_bounds.Include(collection->global_bounds());
      conduit::Node &n_gb = n_bounds->fetch("__all_topologies__");
      detail::viskores_bounds_to_conduit_node(global_bounds,n_gb);

      std::vector<std::string> topo_names = collection->topology_names();
      // get the bounds for each named topology
      for(auto topo_name : topo_names)
      {
          viskores::Bounds topo_bounds;
          topo_bounds.Include(collection->global_topology_bounds(topo_name));
          conduit::Node &curr = n_bounds->fetch(topo_name);
          detail::viskores_bounds_to_conduit_node(topo_bounds,curr);
      }
    }

    set_output<conduit::Node>(n_bounds);
}


//-----------------------------------------------------------------------------
VTKHUnionBounds::VTKHUnionBounds()
:Filter()
{
// empty
}

//-----------------------------------------------------------------------------
VTKHUnionBounds::~VTKHUnionBounds()
{
// empty
}

//-----------------------------------------------------------------------------
void
VTKHUnionBounds::declare_interface(Node &i)
{
    i["type_name"] = "vtkh_union_bounds";
    i["port_names"].append() = "a";
    i["port_names"].append() = "b";
    i["output_port"] = "true";
}


//-----------------------------------------------------------------------------
void
VTKHUnionBounds::execute()
{
    if(!input(0).check_type<conduit::Node>())
    {
        ASCENT_ERROR("'a' must be a conduit::Node * instance");
    }

    if(!input(1).check_type<conduit::Node>())
    {
        ASCENT_ERROR("'b' must be a conduit::Node * instance");
    }

    conduit::Node *result =  new conduit::Node();
    conduit::Node *a_node =  input<conduit::Node>(0);
    conduit::Node *b_node =  input<conduit::Node>(1);

    // we want all unique child names between the two nodes
    std::set<std::string> c_names;

    for(auto c_name : a_node->child_names())
    {
        c_names.insert(c_name);
    }

    for(auto c_name : b_node->child_names())
    {
        c_names.insert(c_name);
    }

    // now we have unique names
    for(auto c_name : c_names)
    {
        viskores::Bounds bounds;
        if(a_node->has_child(c_name))
        {
            viskores::Bounds curr_bounds;
            detail::conduit_node_to_viskores_bounds(a_node->fetch(c_name),curr_bounds);
            bounds.Include(curr_bounds);
        }
        
        if(b_node->has_child(c_name))
        {
            viskores::Bounds curr_bounds;
            detail::conduit_node_to_viskores_bounds(b_node->fetch(c_name),curr_bounds);
            bounds.Include(curr_bounds);
        }

        conduit::Node &r = result->fetch(c_name);
        detail::viskores_bounds_to_conduit_node(bounds,r);
    }

    set_output<conduit::Node>(result);
}

//-----------------------------------------------------------------------------
AddPlot::AddPlot()
:Filter()
{
// empty
}

//-----------------------------------------------------------------------------
AddPlot::~AddPlot()
{
// empty
}

//-----------------------------------------------------------------------------
void
AddPlot::declare_interface(Node &i)
{
    i["type_name"] = "add_plot";
    i["port_names"].append() = "scene";
    i["port_names"].append() = "plot";
    i["output_port"] = "true";
}

//-----------------------------------------------------------------------------
void
AddPlot::execute()
{
    if(!input(0).check_type<detail::AscentScene>())
    {
        ASCENT_ERROR("'scene' must be a AscentScene * instance");
    }

    if(!input(1).check_type<detail::RendererContainer >())
    {
        ASCENT_ERROR("'plot' must be a detail::RendererContainer * instance");
    }

    detail::AscentScene *scene = input<detail::AscentScene>(0);
    detail::RendererContainer * cont = input<detail::RendererContainer>(1);

    // this plot might have been created from a failed pipeline
    // so check to see if this is valid and only pass it on if
    // it is
    if(cont->is_valid())
    {
      scene->add_renderer_container(cont);
    }
    set_output<detail::AscentScene>(scene);
}

//-----------------------------------------------------------------------------
CreatePlot::CreatePlot()
:Filter()
{
// empty
}

//-----------------------------------------------------------------------------
CreatePlot::~CreatePlot()
{
// empty
}

//-----------------------------------------------------------------------------
void
CreatePlot::declare_interface(Node &i)
{
    i["type_name"] = "create_plot";
    i["port_names"].append() = "a";
    i["output_port"] = "true";

    // ----------- Define Param Schema -----------
    conduit::Node &param_schema = i["param_schema"];
    param_schema["type"] = "object";
    param_schema["additionalProperties"] = false;

    // Plot types:
    // - "wireframe" is an alias for "mesh"
    // - "surface"   is an alias for "pseudocolor" with a solid color table
    string_enum_schema(param_schema["properties/type"],
                       {"mesh", "wireframe", "pseudocolor", "surface", "volume"});
    ignore_schema(param_schema["properties/pipeline"]);
    string_schema(param_schema["properties/topology"]);

    detail::color_table_schema(param_schema["properties/color_table"]);

    param_schema["required"].append() = "type";

    // --- Is Mesh (or alias) ---
    {
        // properties are still added at the root level and then limited through forbids
        ignore_schema(param_schema["properties/overlay"]);
        ignore_schema(param_schema["properties/show_internal"]);

        conduit::Node &mesh_schema = param_schema["oneOf"].append();
        mesh_schema["type"] = "object";
        mesh_schema["properties/type/constraints/const"] = "mesh";
        mesh_schema["constraints/forbid"] = "field";
        mesh_schema["constraints/forbid"] = "min_value";
        mesh_schema["constraints/forbid"] = "max_value";
        mesh_schema["constraints/forbid"] = "samples";
        mesh_schema["constraints/forbid"] = "points";

        conduit::Node &wireframe_schema = param_schema["oneOf"].append();
        wireframe_schema["type"] = "object";
        wireframe_schema["properties/type/constraints/const"] = "wireframe";
        wireframe_schema["constraints/forbid"] = "field";
        wireframe_schema["constraints/forbid"] = "min_value";
        wireframe_schema["constraints/forbid"] = "max_value";
        wireframe_schema["constraints/forbid"] = "samples";
        wireframe_schema["constraints/forbid"] = "points";
    }

    // --- Is Pseudocolor (or alias) / Volume ---
    {
        // properties are still added at the root level and then limited through forbids
        ignore_schema(param_schema["properties/field"]);
        ignore_schema(param_schema["properties/min_value"]);
        ignore_schema(param_schema["properties/max_value"]);
        ignore_schema(param_schema["properties/samples"]);
        
        conduit::Node &points_schema = param_schema["properties/points"];
        points_schema["type"] = "object";
        points_schema["additionalProperties"] = false;
        ignore_schema(points_schema["properties/radius"]);
        ignore_schema(points_schema["properties/radius_delta"]);
        string_enum_schema(points_schema["properties/glyph_type"],
                           {"sphere", "cube", "axes"});

        conduit::Node &pseudocolor_schema = param_schema["oneOf"].append();
        pseudocolor_schema["type"] = "object";
        pseudocolor_schema["properties/type/constraints/const"] = "pseudocolor";
        pseudocolor_schema["constraints/forbid"] = "overlay";
        pseudocolor_schema["constraints/forbid"] = "show_internal";

        conduit::Node &surface_schema = param_schema["oneOf"].append();
        surface_schema["type"] = "object";
        surface_schema["properties/type/constraints/const"] = "surface";
        surface_schema["constraints/forbid"] = "overlay";
        surface_schema["constraints/forbid"] = "show_internal";

        conduit::Node &volume_schema = param_schema["oneOf"].append();
        volume_schema["type"] = "object";
        volume_schema["properties/type/constraints/const"] = "volume";
        volume_schema["constraints/forbid"] = "overlay";
        volume_schema["constraints/forbid"] = "show_internal";
    }
}

//-----------------------------------------------------------------------------
void
CreatePlot::execute()
{
    if(!input(0).check_type<DataObject>())
    {
      ASCENT_ERROR("create_plot input must be a data object");
    }

    DataObject *data_object = input<DataObject>(0);


    if(!data_object->is_valid())
    {
      // this is trying to render a failed pipeline
      detail::RendererContainer *container = new detail::RendererContainer();
      set_output<detail::RendererContainer>(container);
      return;
    }

    std::shared_ptr<VTKHCollection> collection = data_object->as_vtkh_collection();

    conduit::Node &plot_params = params();
    std::string field_name;
    if(plot_params.has_path("field"))
    {
      field_name = plot_params["field"].as_string();
    }

    const std::string requested_type = plot_params["type"].as_string();
    std::string type = requested_type;
    if(type == "wireframe")
    {
      type = "mesh";
    }
    else if(type == "surface")
    {
      type = "pseudocolor";

      // Ensure "surface" renders with a single constant color table.
      // If a non-solid color table is provided, use its first control point.
      if(!plot_params.has_path("color_table/solid") && plot_params.has_path("color_table"))
      {
        viskores::cont::ColorTable ct = parse_color_table(plot_params["color_table"]);
        viskores::cont::ColorTableSamplesRGBA samples;
        if(ct.Sample(2, samples))
        {
          auto portal = samples.Samples.ReadPortal();
          const auto rgba = portal.Get(1);
          plot_params["color_table/solid"] =
            {rgba[0] / 255.0, rgba[1] / 255.0, rgba[2] / 255.0, rgba[3] / 255.0};
        }
      }
    }
    std::string topo_name;
    //if empty field name and not mesh plot
    if(field_name == "")
    {
      bool throw_error = false;
      topo_name = detail::resolve_topology(params(),
                                           this->name(),
                                           collection,
                                           throw_error);
      if(topo_name == "")
      {
        detail::RendererContainer *container = new detail::RendererContainer();
        set_output<detail::RendererContainer>(container);
        return;
      }
    }
    else
    {
      topo_name = collection->field_topology(field_name);
      if(topo_name == "")
      {
        bool throw_error = false;
        detail::field_error(field_name, this->name(), collection, throw_error);
        // don't crash everything, just warn the user and continue
        detail::RendererContainer *container = new detail::RendererContainer();
        set_output<detail::RendererContainer>(container);
        return;
      }
    }
    // we now have the topo_name
    
    vtkh::DataSet &data = collection->dataset_by_topology(topo_name);

    if(data.GlobalIsEmpty())
    {
      std::string fpath = filter_to_path(this->name());
      ASCENT_INFO(fpath<<" "<<type<<" plot yielded no data, i.e., no cells remain");
    }

    vtkh::Renderer *renderer = nullptr;

    if(type == "pseudocolor")
    {
      bool is_point_mesh = data.IsPointMesh();
      if(is_point_mesh)
      {
        vtkh::PointRenderer *p_renderer = new vtkh::PointRenderer();
        p_renderer->UseCells();
        if(plot_params.has_path("points/glyph_type"))
        {
          const std::string glyph_type = plot_params["points/glyph_type"].as_string();
          if(glyph_type == "cube")
          {
            p_renderer->SetGlyphType(viskores::rendering::GlyphType::Cube);
          }
          else if(glyph_type == "axes")
          {
            p_renderer->SetGlyphType(viskores::rendering::GlyphType::Axes);
          }
        }
        if(plot_params.has_path("points/radius"))
        {
          float radius = plot_params["points/radius"].to_float32();
          p_renderer->SetBaseRadius(radius);
        }
        // default is to use a constant radius
        // if the radius delta is present, we will
        // vary radii based on the scalar value
        if(plot_params.has_path("points/radius_delta"))
        {
          float radius = plot_params["points/radius_delta"].to_float32();
          p_renderer->UseVariableRadius(true);
          p_renderer->SetRadiusDelta(radius);
        }
        renderer = p_renderer;
      }
      else
      {
        renderer = new vtkh::RayTracer();
      }

    }
    else if(type == "volume")
    {
      vtkh::VolumeRenderer *vren = new vtkh::VolumeRenderer();
      if(plot_params.has_path("samples"))
      {
        int samples = plot_params["samples"].to_int32();
        vren->SetNumberOfSamples(samples);
      }
      renderer = vren;
    }
    else if(type == "mesh")
    {
      renderer = new vtkh::MeshRenderer();
    }
    else
    {
        ASCENT_ERROR("create_plot unknown plot type '"<<requested_type<<"'");
    }

    // get the plot params
    if(plot_params.has_path("color_table"))
    {
      viskores::cont::ColorTable color_table = parse_color_table(plot_params["color_table"]);
      if(type != "mesh")
      {
        if(plot_params["color_table"].has_path("annotation"))
        {
          if(plot_params["color_table/annotation"].as_string() == "false")
          {
            renderer->DisableColorBar();
          }
        }
        if(type != "volume")
        {
          if(plot_params["color_table"].has_path("discrete"))
          {
            if(plot_params["color_table/discrete"].as_string() == "true")
            {
              renderer->SetDiscrete();
            }
          }
        }
      }

      if(plot_params["color_table"].has_path("solid"))
      {
        renderer->DisableColorBar();
      }
      renderer->SetColorTable(color_table);
    }

    viskores::Range scalar_range;
    if(plot_params.has_path("min_value"))
    {
      scalar_range.Min = plot_params["min_value"].to_float64();
    }

    if(plot_params.has_path("max_value"))
    {
      scalar_range.Max = plot_params["max_value"].to_float64();
    }

    renderer->SetRange(scalar_range);

    if(field_name != "")
    {
      renderer->SetField(field_name);
    }
    else
    {
      const std::string fname = "constant_mesh_field";
      data.AddConstantPointField(0.f, fname);
      renderer->SetField(fname);
    }


    if(type == "mesh")
    {
      vtkh::MeshRenderer *mesh = dynamic_cast<vtkh::MeshRenderer*>(renderer);
      if(field_name == "" && !plot_params.has_path("color_table"))
      {
        mesh->SetUseForegroundColor(true);
      }

      mesh->SetIsOverlay(true);
      if(plot_params.has_path("overlay"))
      {
        if(plot_params["overlay"].as_string() == "false")
        {
          mesh->SetIsOverlay(false);
        }
      }

      if(plot_params.has_path("show_internal"))
      {
        if(plot_params["show_internal"].as_string() == "true")
        {
          mesh->SetShowInternal(true);
        }
      }
    } // is mesh

    std::string key = this->name() + "_cont";

    detail::RendererContainer *container
      = new detail::RendererContainer(key,
                                      &graph().workspace().registry(),
                                      renderer,
                                      collection,
                                      topo_name,
                                      *data_object);

    set_output<detail::RendererContainer>(container);

}


//-----------------------------------------------------------------------------
CreateScene::CreateScene()
: Filter()
{}

//-----------------------------------------------------------------------------
CreateScene::~CreateScene()
{}

//-----------------------------------------------------------------------------
void
CreateScene::declare_interface(Node &i)
{
    i["type_name"]   = "create_scene";
    i["output_port"] = "true";
    i["port_names"] = DataType::empty();
}

//-----------------------------------------------------------------------------
void
CreateScene::execute()
{
    detail::AscentScene *scene = new detail::AscentScene(&graph().workspace().registry());
    set_output<detail::AscentScene>(scene);
}

//-----------------------------------------------------------------------------
ExecScene::ExecScene()
  : Filter()
{

}

//-----------------------------------------------------------------------------
ExecScene::~ExecScene()
{

}

//-----------------------------------------------------------------------------
void
ExecScene::declare_interface(conduit::Node &i)
{
    i["type_name"] = "exec_scene";
    i["port_names"].append() = "scene";
    i["port_names"].append() = "renders";
    i["output_port"] = "false";
}

//-----------------------------------------------------------------------------
void generate_camera_meshes(conduit::Node &image_data)
{
  conduit::Node &camera = image_data["camera"];

  if(camera.has_child("2d"))
  {
    // skip cam mesh for 2d cam mode
    return;
  }

  conduit::Node &cam_frust = camera["camera_frustum_mesh"];
  // std::string image_name = image_data["image_name"].as_string();

  // Scene Bounds Mesh
  float64_accessor scene_bounds = image_data["scene_bounds"].value();
  double x_scene_bounds[] = {scene_bounds[0], scene_bounds[0], scene_bounds[0], scene_bounds[0],
                             scene_bounds[3], scene_bounds[3], scene_bounds[3], scene_bounds[3]};
  double y_scene_bounds[] = {scene_bounds[1], scene_bounds[1], scene_bounds[4], scene_bounds[4],
                             scene_bounds[1], scene_bounds[1], scene_bounds[4], scene_bounds[4]};
  double z_scene_bounds[] = {scene_bounds[2], scene_bounds[5], scene_bounds[5], scene_bounds[2],
                             scene_bounds[2], scene_bounds[5], scene_bounds[5], scene_bounds[2]};

  cam_frust["coordsets/scene_bounds_coords/type"] = "explicit";
  cam_frust["coordsets/scene_bounds_coords/values/x"].set(x_scene_bounds, 8);
  cam_frust["coordsets/scene_bounds_coords/values/y"].set(y_scene_bounds, 8);
  cam_frust["coordsets/scene_bounds_coords/values/z"].set(z_scene_bounds, 8);

  cam_frust["topologies/scene_bounds_topo/type"] = "unstructured";
  cam_frust["topologies/scene_bounds_topo/coordset"] = "scene_bounds_coords";
  cam_frust["topologies/scene_bounds_topo/elements/shape"]  = "line";
  cam_frust["topologies/scene_bounds_topo/elements/connectivity"] = {0,1,1,2,2,3,3,0,
                                                                     4,5,5,6,6,7,7,4,
                                                                     0,4,1,5,2,6,3,7};

  // Initializing look vector from position to the "look_at" point of interest
  float64_accessor position = camera["position"].value();
  float64_accessor look_at = camera["look_at"].value();
  viskores::Vec<viskores::Float64,3> viskores_look_at(look_at[0], look_at[1], look_at[2]);
  viskores::Vec<viskores::Float64,3> viskores_position(position[0], position[1], position[2]);
  viskores::Vec<viskores::Float64,3> viskores_look = viskores_look_at - viskores_position;
  viskores::Normalize(viskores_look);

  // Initializing and normalizing up vector
  float64_accessor up = camera["up"].value();
  viskores::Vec<viskores::Float64,3> viskores_up(up[0], up[1], up[2]);

  viskores::Vec<viskores::Float64,3> forward(0,0,-1);
  double angle_between = viskores::ACos(viskores::Dot(forward, viskores_look)) / viskores::Pi() * 180;

  // If the look vector has been rotated by a certain angle, adjust the camera up vector to match
  if (viskores::Abs(angle_between) >= 0.001) {
    viskores::Vec<viskores::Float64,3> axisOfRotation = viskores::Cross(viskores_look, forward);
    viskores_up =
      viskores::Transform3DVector(viskores::Transform3DRotate(-angle_between, axisOfRotation), viskores_up);
  }
  viskores::Normalize(viskores_up);

  // Identifying points where the look vector intersects with the near and far frustum planes
  double near_dist = camera["near_plane"].to_value();
  double far_dist = camera["far_plane"].to_value();
  viskores::Vec<viskores::Float64,3> viskores_side = viskores::Cross(viskores_up, viskores_look);
  viskores::Vec<viskores::Float64,3> look_near_pt = (viskores_look * near_dist) + viskores_position;
  viskores::Vec<viskores::Float64,3> look_far_pt = (viskores_look * far_dist) + viskores_position;

  // Calculating the bounds of the camera frustums
  int image_height = image_data["image_height"].to_value();
  int image_width = image_data["image_width"].to_value();
  double image_aspect = static_cast<double>(image_width) / static_cast<double>(image_height);
  double fov = camera["fov"].to_value();
  double zoom = camera["zoom"].to_value();
  // Near frustum
  double frust_near_height = near_dist * viskores::Tan(fov * 0.5 * viskores::Pi() / 180.0) / zoom;
  double frust_near_width  = frust_near_height;
  viskores::Vec<viskores::Float64,3> near_frust_ll = look_near_pt + (-1 * viskores_up * frust_near_height)
                                             + (viskores_side * frust_near_width * image_aspect );
  viskores::Vec<viskores::Float64,3> near_frust_lr = look_near_pt + (-1 * viskores_up * frust_near_height)
                                             + (-1 * viskores_side * frust_near_width * image_aspect);
  viskores::Vec<viskores::Float64,3> near_frust_ur = look_near_pt + (viskores_up * frust_near_height)
                                             + (-1 * viskores_side * frust_near_width * image_aspect);
  viskores::Vec<viskores::Float64,3> near_frust_ul = look_near_pt + (viskores_up * frust_near_height)
                                             + (viskores_side * frust_near_width * image_aspect);
  // Far frustum
  double frust_far_height = far_dist * viskores::Tan(fov * 0.5 * viskores::Pi() / 180.0) / zoom;
  double frust_far_width  = frust_far_height;
  viskores::Vec<viskores::Float64,3> far_frust_ll = look_far_pt + (-1 * viskores_up * frust_far_height)
                                            + (viskores_side * frust_far_width * image_aspect);
  viskores::Vec<viskores::Float64,3> far_frust_lr = look_far_pt + (-1 * viskores_up * frust_far_height)
                                            + (-1 * viskores_side * frust_far_width * image_aspect);
  viskores::Vec<viskores::Float64,3> far_frust_ur = look_far_pt + (viskores_up * frust_far_height)
                                            + (-1 * viskores_side * frust_far_width * image_aspect);
  viskores::Vec<viskores::Float64,3> far_frust_ul = look_far_pt + (viskores_up * frust_far_height)
                                            + (viskores_side * frust_far_width * image_aspect);

  // Assembling frustum mesh
  viskores::Vec<viskores::Float64,3> up_vector_pt = viskores_up * (far_dist - near_dist) * 0.5 + look_near_pt;
  double x_val_frust[] = {near_frust_ll[0],near_frust_lr[0],near_frust_ur[0],near_frust_ul[0],
                          far_frust_ll[0], far_frust_lr[0], far_frust_ur[0], far_frust_ul[0],
                          look_near_pt[0],  look_far_pt[0], up_vector_pt[0]};
  double y_val_frust[] = {near_frust_ll[1],near_frust_lr[1],near_frust_ur[1],near_frust_ul[1],
                          far_frust_ll[1], far_frust_lr[1], far_frust_ur[1], far_frust_ul[1],
                          look_near_pt[1],  look_far_pt[1], up_vector_pt[1]};
  double z_val_frust[] = {near_frust_ll[2],near_frust_lr[2],near_frust_ur[2],near_frust_ul[2],
                          far_frust_ll[2], far_frust_lr[2], far_frust_ur[2], far_frust_ul[2],
                          look_near_pt[2],  look_far_pt[2], up_vector_pt[2]};

  cam_frust["coordsets/camera_frustum_coords/type"] = "explicit";
  cam_frust["coordsets/camera_frustum_coords/values/x"].set(x_val_frust, 11);
  cam_frust["coordsets/camera_frustum_coords/values/y"].set(y_val_frust, 11);
  cam_frust["coordsets/camera_frustum_coords/values/z"].set(z_val_frust, 11);

  cam_frust["topologies/camera_frustum_topo/type"] = "unstructured";
  cam_frust["topologies/camera_frustum_topo/coordset"] = "camera_frustum_coords";
  cam_frust["topologies/camera_frustum_topo/elements/shape"]  = "line";
  cam_frust["topologies/camera_frustum_topo/elements/connectivity"] = {0,1,1,2,2,3,3,0, // Near plane
                                                                       4,5,5,6,6,7,7,4, // Far plane
                                                                       0,4,1,5,2,6,3,7, // Connect
                                                                       8,9,8,10}; // Look Vector

  cam_frust["topologies/clipping_planes_topo/type"] = "unstructured";
  cam_frust["topologies/clipping_planes_topo/coordset"] = "camera_frustum_coords";
  cam_frust["topologies/clipping_planes_topo/elements/shape"]  = "quad";
  cam_frust["topologies/clipping_planes_topo/elements/connectivity"] = {0,1,2,3,  // Near plane
                                                                       4,5,6,7,  // Far plane
                                                                       0,1,5,4,  // Lower plane
                                                                       2,3,7,6,  // Upper plane
                                                                       0,3,7,4,  // Left plane
                                                                       1,2,6,5}; // Right plane
}

//-----------------------------------------------------------------------------
void
ExecScene::execute()
{
    if(!input(0).check_type<detail::AscentScene>())
    {
        ASCENT_ERROR("'scene' must be a AscentScene * instance");
    }

    if(!input(1).check_type<std::vector<vtkh::Render> >())
    {
        ASCENT_ERROR("'renders' must be a std::vector<vtkh::Render> * instance");
    }

    detail::AscentScene *scene = input<detail::AscentScene>(0);
    std::vector<vtkh::Render> *renders = input<std::vector<vtkh::Render>>(1);
    scene->execute(*renders);

    // the images should exist now so add them to the image list
    // this can be used for the web server or jupyter

    if(!graph().workspace().registry().has_entry("image_list"))
    {
      conduit::Node *image_list = new conduit::Node();
      graph().workspace().registry().add<Node>("image_list", image_list,1);
    }

    conduit::Node *image_list = graph().workspace().registry().fetch<Node>("image_list");
    for(int i = 0; i < renders->size(); ++i)
    {
      const std::string image_name = renders->at(i).GetImageName() + ".png";
      conduit::Node image_data;
      image_data["image_name"] = image_name;
      image_data["image_width"] = renders->at(i).GetWidth();
      image_data["image_height"] = renders->at(i).GetHeight();

      // check for 2d vs 3d camera
      if(renders->at(i).GetCamera().GetMode() ==  viskores::rendering::Camera::Mode::TwoD)
      {
        viskores::Bounds bounds =  renders->at(i).GetCamera().GetViewRange2D();
        double view_2d[4] = {bounds.X.Min,
                             bounds.Y.Min,
                             bounds.X.Max,
                             bounds.Y.Max};

        image_data["camera/2d"].set(view_2d,4);
      }
      else
      {
        image_data["camera/position"].set(&renders->at(i).GetCamera().GetPosition()[0],3);
        image_data["camera/look_at"].set(&renders->at(i).GetCamera().GetLookAt()[0],3);
        image_data["camera/up"].set(&renders->at(i).GetCamera().GetViewUp()[0],3);
        image_data["camera/zoom"] = renders->at(i).GetCamera().GetZoom();
        image_data["camera/fov"] = renders->at(i).GetCamera().GetFieldOfView();
        image_data["camera/near_plane"] = renders->at(i).GetCamera().GetClippingRange().Min;
        image_data["camera/far_plane"] = renders->at(i).GetCamera().GetClippingRange().Max;
      }
      auto pan_vals = renders->at(i).GetCamera().GetPan();
      image_data["camera/xpan"] = pan_vals[0];
      image_data["camera/ypan"] = pan_vals[1];
      viskores::Bounds bounds=  renders->at(i).GetSceneBounds();
      double coord_bounds [6] = {bounds.X.Min,
                                 bounds.Y.Min,
                                 bounds.Z.Min,
                                 bounds.X.Max,
                                 bounds.Y.Max,
                                 bounds.Z.Max};

      image_data["scene_bounds"].set(coord_bounds, 6);

      generate_camera_meshes(image_data);
      image_list->append() = image_data;
    }

}
//-----------------------------------------------------------------------------

//-----------------------------------------------------------------------------
};
//-----------------------------------------------------------------------------
// -- end ascent::runtime::filters --
//-----------------------------------------------------------------------------


//-----------------------------------------------------------------------------
};
//-----------------------------------------------------------------------------
// -- end ascent::runtime --
//-----------------------------------------------------------------------------


//-----------------------------------------------------------------------------
};
//-----------------------------------------------------------------------------
// -- end ascent:: --
//-----------------------------------------------------------------------------
